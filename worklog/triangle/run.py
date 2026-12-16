import subprocess, sys, json, io
from pathlib import Path
import numpy as np
from PIL import Image
from track1.arm_spec import SWAP_PARK
from track1.arm_spec import HOME
from track1.swap_v2 import LocalMotion
from track1.stack_mount import stack_urdf
root = Path(__file__).parent
import os
script = (root / 'physics.py').resolve()
root = Path('runs/triangle')
root.mkdir(exist_ok=True, parents=True)
friction = [arg.split('=', 1)[1] for arg in sys.argv[7:] if arg.startswith('--table-mu=')]
proc = subprocess.Popen([sys.executable, '-u', str(script), str(stack_urdf()), *friction], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=dict(os.environ, PYTHONPATH=str(Path.cwd())))

def call(op, **kw):
    proc.stdin.write((json.dumps(dict(op=op, **kw), default=lambda x: x.tolist()) + '\n').encode())
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line.startswith(b'{'):
        raise RuntimeError(line[:200])
    a = json.loads(line)
    return (a, [proc.stdout.read(n) for n in a['sizes']])
from track1.front_cube import FrontCubeLocator

from worklog.triangle.feedback import register, seam_pixels, next_stop, stroke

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
    return register(shifted) if align else shifted


def detect(color, d, shift):
    rgb = front(shift)
    loc = FrontCubeLocator(k, ex)
    loc.corners = np.array([[x, y * d, z] for x, y in [(-0.0205, 0), (0.0205, 0), (0, 0.02)] for z in (0.0, 0.03)])
    est = loc.locate(rgb, color, max_residual_px=4)
    if est is None:
        raise RuntimeError('vision')
    return est



def attempt(seed, movie):
    noise = np.random.default_rng([seed, 572])
    shift = tuple(noise.choice([-1, 1], 2).tolist()) if biased else (0, 0)
    delta = noise.uniform(-.004, .004, 2) if biased else np.zeros(2)
    readings = []
    rng = np.random.default_rng(seed)
    points = {c: [rng.uniform(0.19, 0.23), 0.179 + d * rng.uniform(0.09, 0.135), 0 if d == 1 else np.pi] for c, d in [('red', 1), ('green', -1)]}
    state = call('reset', seed=seed, points=points)[0]
    u = np.tile(HOME, 2)
    frames = []
    events = []
    t = 0

    def move(pose, grip, n, label):
        nonlocal t
        u[sl] = np.r_[pose, grip]
        a, im = call('step', u=u, n=n, movie=movie)
        frames.extend(im)
        t += n
        events.append([t, label, round(a['q'][sl][-1], 3)])
        if a['stop']:
            raise RuntimeError('collision')
    try:
        for side, c, d in [('left', 'red', 1), ('right', 'green', -1)]:
            sl = arms[side].slices[side]
            move(SWAP_PARK[sl][:5], 1.0, 25, 'clear')
        for side, c, d in [('left', 'red', 1), ('right', 'green', -1)]:
            arm = arms[side]
            sl = arm.slices[side]
            x, y = detect(c, d, shift)
            axis = np.array([0.0, -d, 0.0])

            def ik(x, y, z):
                goal = np.array([x, y, z]) - origins[side] - axis * offset
                pose, err = arm._solve(goal, HOME[:5], 0, axis)
                if err > 0.004:
                    raise RuntimeError('ik ' + str(err))
                return pose
            gx = 0.202
            gy = 0.179 + d * (0.001 if d == 1 else gap) + delta[0 if d == 1 else 1]
            move(ik(x, y, 0.074), 0.55, 60, 'above')
            move(ik(x, y, h), 0.55, 32, 'down')
            move(ik(x, y, h), 0.0, 28, 'close')
            move(ik(x, y, 0.075), 0.0, 30, 'lift')
            move(ik(gx, gy, 0.075), 0.0, 50, 'carry')
            z = h + (0.002 if d == 1 or push_enabled else 0.032)
            move(ik(gx, gy, z), 0.0, 40, 'lower')
            # Limit jaw travel near the stationary red prism.
            narrow = close_place and side == 'right'
            move(ik(gx, gy, z), 0.20 if narrow else 0.28, 20, 'release')
            move(ik(gx, gy, 0.075), 0.24 if narrow else 0.45, 30, 'up')
            if push_enabled and side == 'right':
                # Close above the table. Pinch along X so the side of the
                # fingers faces +Y. The waypoint height refers to the URDF tip.
                def push(y, z):
                    pose, err = arm._solve([.202, y, z], HOME[:5], 0, np.array([1., 0., 0.]))
                    if err > .002:
                        raise RuntimeError('push IK ' + str(err))
                    return pose

                def brace(y, z):
                    goal = np.array([.202, y, z]) - origins['left']
                    pose, err = arms['left']._solve(goal, HOME[:5], 0, [0., 1., 0.])
                    if err > .002:
                        raise RuntimeError('brace IK ' + str(err))
                    u[:6] = np.r_[pose, 0.]

                start = .117 if close_place else .107
                move(push(start, .079), 0., 30, 'prepare')
                if brace_enabled:
                    brace(.244, .079)
                    move(push(start, .079), 0., 55, 'approach')
                    brace(.244, .012)
                move(push(start, .012), 0., 28, 'behind')
                end = 158 if brace_enabled else 162
                first = 118 if close_place else 108
                for y in np.linspace(first / 1000, end / 1000, (end - first) // 2 + 1):
                    if brace_enabled:
                        brace(max(.218, .244 - (y - .116)), .012)
                    move(push(y, .012), 0., 3, 'push')
                if brace_enabled:
                    for mm in range(1, 9):
                        brace((218 + mm) / 1000, .012)
                        move(push(.158 - mm / 1000, .012), 0., 3, 'soft')
                move(push(.112, .012), 0., 24, 'back')
                for iteration in range(limit + 1):
                    readings.append(seam_pixels(front(shift)))
                    end = next_stop(readings, end)
                    if iteration == limit or end is None:
                        break
                    for y, ticks in stroke(end):
                        move(push(y, .012), 0., ticks, 'nudge')
                if brace_enabled:
                    for mm in range(228, 245, 2):
                        brace(mm / 1000, .012)
                        move(push(.112, .012), 0., 3, 'unbrace')
                    brace(.244, .079)
                move(push(.112, .079), 0., 24, 'clear_push')
                if brace_enabled:
                    u[:6] = SWAP_PARK[:6]
            move(SWAP_PARK[sl][:5], 1.0, 65, 'park')
        move(SWAP_PARK[sl][:5], 1.0, 35, 'hold')
    except RuntimeError as exc:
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
