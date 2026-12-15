"""Attempt one two-arm inspection of an exposed print in a physics pile."""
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
from track1.spell.paint import BACK, FACE_GRID, paint_labels
from .bench import Bench, FRONT
from .inspect_air import read_wrist, SHOW, WATCH
from .motion import MotionError, BoardReader
from .pile import drop


def candidates(rgb, k):
    # Project possible square faces on the first four levels of a stack.
    paint = paint_labels(rgb)
    for swatch in np.unique(paint):
        if not swatch:
            continue
        components, _ = ndimage.label(paint == swatch)
        for label, box in enumerate(ndimage.find_objects(components), 1):
            v,u = np.where(components[box] == label)
            if len(u) < 700:
                continue
            xy = np.array([v+box[0].start+.5-k[1,2],u+box[1].start+.5-k[0,2]])
            yaw = BoardReader._heading(xy)
            axes = Rotation.from_euler('z',yaw).as_matrix()[:2,:2]
            local = axes.T @ xy
            width = np.ptp(local,axis=1)
            if min(width)<40 or max(width)>63 or np.ptp(width)>4:
                continue
            center = axes @ (local.max(axis=1)+local.min(axis=1))/2
            scores=[]
            for level in range(1,5):
                scale = k[0,0]/(FRONT[2]-.03*level)
                delta = abs(width.mean()+1 - .029*scale)
                if delta>4:
                    continue
                for spin in range(4):
                    grid = center[:,None]+(axes @ np.linalg.matrix_power(np.array([[0,-1],[1,0]]),spin) @ FACE_GRID)*scale
                    v,u = (grid+k[[1,0],[2,2],None]).astype(int)
                    if u.min()<0 or u.max()>=640 or v.min()<0 or v.max()>=480:
                        continue
                    costs = BoardReader.read_print(rgb,u,v)
                    scores.extend((c+delta*.025, ch, spin, level) for ch,c in costs.items())
            if not scores:
                continue
            scores.sort()
            err,ch,spin,level = scores[0]
            margin = next(c for c,f,_,_ in scores if f!=ch) - err
            if err > .23 or margin<.025:
                continue
            pos = FRONT[:2]+center*(FRONT[2]-.03*level)/k[0,0]
            yield pos, level, yaw, ch, spin, err


def select(arm, rgb, k):
    options = []
    for xy, level, yaw, ch, spin, err in candidates(rgb, k):
        try:
            moves = list(arm.pinch(xy, yaw, (level-1)*.03))
        except MotionError:
            continue
        # Prefer upper layers and the near edge of the pile.
        score = .4*(level-1) - np.linalg.norm(xy-[.215, .09]) - err*.3
        options.append((score, moves, ch, spin, xy, level))
    return max(options, key=lambda option: option[0], default=None)


def attempt(env, arm, seed, media):
    scene = drop(env, seed)
    start = env.render()
    choice = select(arm, start, env.cameras["front"].get_intrinsic_matrix())
    result = dict(seed=seed, success=False)
    if choice is None:
        return dict(result, error="No reachable print")
    _, moves, ch, spin, xy, level = choice
    result.update(top=ch, spin=spin, xy=xy.tolist(), level=level)
    frames = []
    contact = False
    held = set(env.blocks)

    def move(target, steps, checking=False):
        nonlocal contact
        for _ in range(steps):
            env.step(np.r_[WATCH, target])
            pairs = set(env._active_contacts())
            for pair in pairs:
                if (any(k.startswith("left_") for k in pair)
                        and any(k.startswith(("right_", "tile_")) for k in pair)):
                    contact = True
            if checking:
                held.intersection_update([k for k, (a, _) in env.blocks.items()
                    if all(frozenset((a.name, "right_"+link)) in pairs for link in GRIPPER_LINKS)])
            if media and env.steps % 4 == 0:
                frames.append(Image.fromarray(env.overview()))

    for w in moves:
        move(w.target, w.steps)
    for target in np.linspace(moves[-1].target, SHOW, 87):
        move(target, 1, True)
    move(SHOW, 14, True)
    wrist = env.render_cameras("left_wrist")["left_wrist"]
    if media:
        media.mkdir()
        Image.fromarray(wrist).save(media/"wrist.png")
        Image.fromarray(start).save(media/"front.png")
        frames[0].save(media/"pick.gif", save_all=True, append_images=frames[1:], duration=90, loop=0)
    try:
        result["observed"], result["cost"] = read_wrist(wrist, spin, ch not in ascii_uppercase)
    except MotionError as exc:
        result["error"] = str(exc)
    # Post-hoc evaluation. The controller doesn't see block IDs or contacts.
    result.update(held=sorted(held), contact=contact, ticks=env.steps-scene["ticks"])
    if len(held) != 1:
        return dict(result, error="No continuous single-block grip")
    key, = held
    up = scene["final"][key]["up"]
    pair = (key, BACK[key]) if up == "letter" else (BACK[key], key)
    result["success"] = (not contact and up != "side_or_tilt"
                         and pair == (ch, result.get("observed")))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--record", type=int, nargs="+", default=[])
    args = p.parse_args()
    args.out.mkdir(parents=True)
    env = Bench()
    try:
        arm = env.controller()
        rows = []
        for seed in args.seeds:
            media = args.out/str(seed) if seed in args.record else None
            row = attempt(env, arm, seed, media)
            rows.append(row)
            print(ascii(row), flush=True)
        report = dict(sapien=version("sapien"), trials=rows)
        (args.out/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    main()
