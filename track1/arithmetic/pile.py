"""Drop all 26 double-sided cubes into the shared area. No placement correction."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
from string import ascii_uppercase

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .bench import Bench, CENTER


def drop(env, seed, media=None, *, layout=None):
    env.reset(seed=seed)
    initial = (layout or loose)(env)
    return settle(env, seed, initial, media)


def loose(env):
    rng = env.np_random
    sites = [(layer, x, y) for layer, n in enumerate((8, 7, 6, 5))
             for x, y in rng.permutation(list(np.ndindex(3, 3)))[:n]]
    offsets = rng.uniform(-.018, .018, (4, 2))
    initial = {}
    for k, (h, x, y) in zip(rng.permutation(list(ascii_uppercase)), sites, strict=True):
        # Minimum distances 53 mm horizontally within a layer and 55 mm
        # vertically between layers exceed the 52 mm cube diagonal.
        pos = np.r_[CENTER + np.array([x-1, y-1])*.057 + offsets[h]
                    + rng.uniform(-.002, .002, 2), .055 + .055*h]
        pose = (Rotation.from_euler("xyz", [*rng.uniform(-.24, .24, 2), rng.uniform(-np.pi, np.pi)])
                * Rotation.from_euler("x", int(rng.integers(4))*np.pi/2))
        quat = pose.as_quat(scalar_first=True)
        env.add(k, pos, quat)
        initial[str(k)] = [*pos.tolist(), *quat.tolist()]
    return initial


def settle(env, seed, initial, media):
    frames = []
    if media:
        media.mkdir()
        frames.append(Image.fromarray(env.render()))
    stable = 0
    for t in range(240):
        env.step(env.home_action)
        if media and t < 60:
            frames.append(Image.fromarray(env.render()))
        slow = all(np.linalg.norm(b.linear_velocity) < .015 and np.linalg.norm(b.angular_velocity) < .20
                   for _, b in env.blocks.values())
        stable = stable + 1 if slow else 0
        if t >= 119 and stable >= 15:
            break
    # These are simulator diagnostics only. The camera-based policy never
    # receives these transforms or individual block identities.
    contacts = set(env._active_contacts())
    final = {}
    for k, (a, _) in env.blocks.items():
        p = a.pose.p
        normal = a.pose.to_transformation_matrix()[2, 2]
        final[k] = dict(xyz=p.tolist(), q=a.pose.q.tolist(),
                        up="letter" if normal > .94 else "symbol" if normal < -.94 else "side_or_tilt",
                        on_table=frozenset(("table", a.name)) in contacts,
                        in_middle=bool(np.all(np.abs(p[:2]-CENTER) < [.082, .078])))
    if media:
        last = Image.fromarray(env.render())
        last.save(media / "settled.png")
        Image.fromarray(env.overview()).save(media / "overview.png")
        frames[0].save(media / "drop.gif", save_all=True, append_images=frames[1:]+[last],
                       duration=[500] + [70]*(len(frames)-1) + [1400], loop=0)
    return dict(seed=seed, ticks=env.steps, settled=stable >= 15,
                raised=sum(v["xyz"][2] > .030 for v in final.values()),
                middle=sum(v["in_middle"] for v in final.values()),
                fallen=sum(v["xyz"][2] < 0 for v in final.values()),
                side_or_tilt=sum(v["up"] == "side_or_tilt" for v in final.values()),
                initial=initial, final=final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct nonnegative seeds")
    args.out.mkdir(parents=True)
    env = Bench()
    try:
        rows = []
        for seed in args.seeds:
            row = drop(env, seed, None if rows else args.out/"first")
            rows.append(row)
            print({k:v for k,v in row.items() if k not in ("initial", "final")}, flush=True)
        report = dict(sapien=version("sapien"), trials=rows)
        (args.out/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    main()
