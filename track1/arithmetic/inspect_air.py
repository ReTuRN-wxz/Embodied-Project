"""Read the opposite symbol from the left wrist while the right hand holds a cube."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from string import ascii_uppercase

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation

from track1.arm_spec import GRIPPER_LINKS
from track1.spell.paint import BACK, FACE_GRID
from .bench import Bench
from .motion import BoardReader, MotionError, templates

# Simulated joint targets, fitted with the course URDF. The left fingers
# stay closed and out of the way. This is not a hardware adapter.
WATCH = np.array([1.2466, -1.6753, .1912, 1.495, 2.7712, 0.])
SHOW = np.array([-1.3232, -1.6753, .8424, .7519, 1.0361, 0.])


def read_wrist(rgb, spin=0, letters=False):
    # The viewing pose fixes the approximate in-plane direction. Estimate the
    # face outline from chroma. The gripper and gray background are neutral.
    mask = np.ptp(rgb, axis=2) > 28
    labels, count = ndimage.label(mask)
    if not count:
        raise MotionError("No painted face")
    y, x = np.where(labels == 1 + np.argmax(np.bincount(labels.ravel())[1:]))
    if x.size < 2500:
        raise MotionError("Incomplete painted face")
    xy = np.array([x + .5, y + .5])
    angle = BoardReader._heading(xy)
    if angle < 0:
        angle += np.pi / 2
    axes = Rotation.from_euler("z", angle).as_matrix()[:2, :2]
    local = axes.T @ xy
    width = np.ptp(local, axis=1)
    mid = (local.min(axis=1) + local.max(axis=1)) / 2
    if min(width) < 72 or max(width) > 150:
        raise MotionError("Unexpected face size")
    # Rounded corners and a visible edge bias the bounding rectangle.
    # Fit small translations and scale changes against all glyphs equally.
    offsets = np.array(np.meshgrid([-4,-2,0,2,4], [-4,-2,0,2,4])).reshape(2, -1)
    # Turning a block over reverses the apparent rotation of its print.
    grid = np.linalg.matrix_power(np.array([[0, -1], [1, 0]]), -spin) @ FACE_GRID
    samples = (width[:, None]*grid[::-1]/.030)[None] * np.array([.95, 1., 1.05])[:, None, None]
    points = (mid + offsets.T)[None, :, :, None] + samples[:, None]
    u, v = np.floor(axes @ points.transpose(2,0,1,3).reshape(2,-1)).astype(int)
    if u.min() < 0 or v.min() < 0 or u.max() >= rgb.shape[1] or v.max() >= rgb.shape[0]:
        raise MotionError("Clipped face")
    levels = rgb[v,u].min(axis=1).astype(float).reshape(-1, FACE_GRID.shape[1])
    levels -= levels.mean(axis=1, keepdims=True)
    levels /= np.maximum(np.linalg.norm(levels,axis=1,keepdims=True), 1e-8)
    costs = {k: float(1 - np.max(levels @ t)) for k,t in templates().items()}
    symbols = sorted(ascii_uppercase if letters else "0123456789+-×÷>=", key=costs.get)
    best, second = symbols[:2]
    if costs[best] > .32 or costs[second] - costs[best] < .025:
        raise MotionError("Uncertain wrist reading")
    return best, costs[best]


def inspect(env, arm, letter, reverse, xy, directory=None):
    env.reset(seed=0)
    env.add(letter, [*xy, .0151], back=reverse)
    cube, body = env.blocks[letter]
    frames = []
    contact = False
    grip = True
    checking = False

    def move(target, n):
        nonlocal contact, grip
        for _ in range(n):
            env.step(target)
            pairs = set(env._active_contacts())
            for pair in pairs:
                if (any(k.startswith("left_") for k in pair)
                        and any(k.startswith("right_") or k == cube.name for k in pair)):
                    contact = True
            if checking:
                grip &= all(frozenset((cube.name, "right_" + k)) in pairs for k in GRIPPER_LINKS)
            if directory and env.steps % 4 == 0:
                frames.append(Image.fromarray(env.overview()))

    def travel(src, dst):
        for target in np.linspace(src, dst, 87):
            move(np.r_[WATCH, target], 1)
        move(np.r_[WATCH, dst], 14)

    move(env.home_action, 12)
    start = env.render()
    poses = arm.reader.poses(start)
    if len(poses) != 1:
        raise MotionError("Cannot locate initial block")
    location, costs, _ = poses[0]
    initial = min(ascii_uppercase, key=costs.get)
    for w in arm.pinch(location):
        move(np.r_[WATCH, w.target], w.steps)
        if w.phase == "descend":
            descent = w.target
    raised = w.target
    checking = True
    travel(raised, SHOW)
    image = env.render_cameras("left_wrist")["left_wrist"]
    read_step = env.steps
    height = float(cube.pose.p[2])
    error = None
    try:
        seen, cost = read_wrist(image)
    except MotionError as exc:
        seen, cost, error = None, None, str(exc)
    if directory:
        directory.mkdir()
        for name, rgb in (("letter", start), ("symbol", image), ("both", env.overview()),
                          ("front", env.render()), ("holder", env.render_cameras("right_wrist")["right_wrist"])):
            Image.fromarray(rgb).save(directory / f"{name}.png")
    travel(SHOW, raised)
    checking = False
    move(np.r_[WATCH, descent[:5], 0.], 38)
    move(np.r_[WATCH, descent], 28)
    move(np.r_[WATCH, raised[:5], .60], 36)
    move(env.home_action, 88)
    if directory:
        Image.fromarray(env.render()).save(directory / "returned.png")
        frames[0].save(directory / "inspect.gif", save_all=True, append_images=frames[1:],
                       duration=70, loop=0)
    delta = float(np.linalg.norm(cube.pose.p[:2]-xy))
    returned = (delta < .012 and cube.pose.to_transformation_matrix()[2,2] > .98
                and frozenset(("table",cube.name)) in env._active_contacts()
                and np.linalg.norm(body.linear_velocity)<.015 and np.linalg.norm(body.angular_velocity)<.20)
    success = initial == letter and seen == reverse and grip and not contact and returned
    return dict(letter=letter, reverse=reverse, detected=initial, observed=seen,
                read_tick=read_step, total_ticks=env.steps, height_m=height, cost=cost,
                grip=bool(grip), observer_contact=contact, returned=bool(returned),
                xy=xy.tolist(), error_mm=delta*1000, error=error, success=bool(success))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--render", action="store_true", help="Record the H trial")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    env = Bench()
    try:
        arm = env.controller()
        rng = np.random.default_rng(args.seed)
        positions = np.array([.215,.135]) + rng.uniform(-.01,.01,(26,2))
        backs = list(BACK.values())
        if args.shuffle:
            rng.shuffle(backs)
        rows = []
        for letter, reverse, xy in zip(ascii_uppercase, backs, positions, strict=True):
            media = args.out / "H" if args.render and letter == "H" else None
            try:
                row = inspect(env, arm, letter, reverse, xy, media)
            except MotionError as exc:
                row = dict(letter=letter, reverse=reverse, error=str(exc), success=False)
            rows.append(row)
            if not row["success"]:
                print(row, flush=True)
        print(sum(r["success"] for r in rows), "/",len(rows),"full inspections")
        report = dict(seed=args.seed, shuffle=args.shuffle, sapien=version("sapien"), trials=rows)
        (args.out/"metrics.json").write_text(json.dumps(report, indent=2),encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    main()
