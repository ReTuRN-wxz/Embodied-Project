import subprocess, sys, json, io
from pathlib import Path
import numpy as np
from PIL import Image
from worklog.triangle.plan import plan
from worklog.triangle.vision import TriangleView, refine_center
from track1.swap_v2 import LocalMotion
from track1.stack_mount import stack_urdf
root = Path(__file__).parent
import os
script = (root / 'physics.py').resolve()
root = Path('runs/triangle')
root.mkdir(exist_ok=True, parents=True)
friction = [arg.split('=', 1)[1] for arg in sys.argv[7:] if arg.startswith('--table-mu=')]
name = next((a.split('=', 1)[1] for a in sys.argv[7:] if a.startswith('--view=')), None)
view = TriangleView(name) if name else None

def call(op, **kw):
    proc.stdin.write((json.dumps(dict(op=op, **kw), default=lambda x: x.tolist()) + '\n').encode())
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line.startswith(b'{'):
        raise RuntimeError(line[:200])
    a = json.loads(line)
    return (a, [proc.stdout.read(n) for n in a['sizes']])
from track1.front_cube import FrontCubeLocator

from worklog.triangle.feedback import register, seam_pixels

options = sys.argv[7:]
push_enabled = "--push" in options
close_place = '--close-place' in options
brace_enabled = '--brace' in options
if brace_enabled and not close_place:
    raise ValueError('--brace requires --close-place')
if close_place and not push_enabled:
    raise ValueError('--close-place requires --push')
biased = '--bias' in options
align = '--register' in options
limit = next((int(a.split('=')[1]) for a in options if a.startswith('--corrections=')), 0)
if not 0 <= limit <= 2 or (limit and '--push' not in options):
    raise ValueError('Use --push with 0 to 2 corrections')


def front(shift):
    rgb = np.asarray(Image.open(io.BytesIO(call('read', views=['front'])[1][0])))
    shifted = np.roll(rgb, shift, (0, 1))
    if view:
        return view.align(shifted) if align else shifted
    return register(shifted) if align else shifted


def detect(color, d, shift):
    rgb = front(shift)
    if 'video' in options:
        Image.fromarray(rgb).save(root / (sys.argv[1]+color+'.png'))
    loc = FrontCubeLocator(view.k, view.ex) if view else FrontCubeLocator(k, ex)
    loc.corners = np.array([[x, y * d, z] for x, y in [(-0.0205, 0), (0.0205, 0), (0, 0.02)] for z in (0.0, 0.03)])
    est = loc.locate(rgb, color, max_residual_px=4)
    if est is None:
        raise RuntimeError('vision')
    return refine_center(loc, rgb, color, est) if view and brace_enabled else est



def attempt(seed, movie):
    noise = np.random.default_rng([seed, 572])
    shift = tuple(noise.choice([-1, 1], 2).tolist()) if biased else (0, 0)
    delta = noise.uniform(-.004, .004, 2) if biased else np.zeros(2)
    readings = []
    rng = np.random.default_rng(seed)
    points = {c: [rng.uniform(0.19, 0.23), 0.179 + d * rng.uniform(0.09, 0.135), 0 if d == 1 else np.pi] for c, d in [('red', 1), ('green', -1)]}
    call('reset', seed=seed, points=points)
    frames = []
    events = []
    t = 0

    def measure():
        frame = front(shift)
        if movie and not readings:
            Image.fromarray(frame).save(root / (sys.argv[1]+'seam.png'))
        return view.seam(frame) if view else seam_pixels(frame)

    try:
        motion = plan(arms, origins, lambda c, d: detect(c, d, shift), measure,
                      readings, recorded=view is not None, offset=offset, h=h,
                      gap=gap, push_enabled=push_enabled, close_place=close_place,
                      brace_enabled=brace_enabled, limit=limit, delta=delta)
        for u, sl, n, label in motion:
            a, im = call('step', u=u, n=n, movie=movie)
            frames.extend(im)
            t += n
            events.append([t, label, round(a['q'][sl][-1], 3)])
            if a['stop']:
                raise RuntimeError('collision')
    except (RuntimeError, ValueError) as exc:
        print(exc)
    result = call('finish')[0]
    log = result['log']
    if movie:
        dest = root / sys.argv[1]
        dest.mkdir(exist_ok=True)
        for i, b in enumerate(frames):
            (dest / f'{i:04}.jpg').write_bytes(b)

    def measures(pos):
        a, b = [np.array(pos[c]) for c in ['red', 'green']]
        return np.round(np.r_[1000 * (a[:2] - b[:2]), np.degrees(np.arctan2(a[4], a[3])), np.degrees(np.arctan2(-b[4], -b[3]))], 2)
    print(seed, len(log), log[-1][3:], measures(log[-1][0]), flush=True)
    return dict(seed=seed, readings=readings, shift=shift, delta=delta.tolist(), events=events, initial=points, trace=log, hits=result["hits"])
proc = subprocess.Popen([sys.executable, '-u', str(script), str(stack_urdf()), *friction], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=dict(os.environ, TRIANGLE_VIEW=name or '', PYTHONPATH=str(Path.cwd())))
try:
    cfg = call('init')[0]
    globals().update(cfg)
    lo = np.array(lo)
    hi = np.array(hi)
    arms = {s: LocalMotion(stack_urdf(), s, sl, dict(front_K=k, front_from_base=ex, wrist_K=wrist), lo[sl], hi[sl]) for s, sl in [('left', slice(0, 6)), ('right', slice(6, 12))]}
    offset, h, gap = [float(x) / 1000 for x in sys.argv[2:5]]
    if close_place and gap != .014:
        raise ValueError('--close-place uses a 14 mm green offset (15 mm total)')
    with (root / (sys.argv[1] + '.jsonl')).open('x') as f:
        for seed in range(int(sys.argv[6]), int(sys.argv[6]) + int(sys.argv[5])):
            print(json.dumps(attempt(seed, 'video' in sys.argv[7:])), file=f, flush=True)
finally:
    proc.stdin.close()
    proc.wait()
