"""Seeded front and wrist RGB spelling evaluation with guarded Stack motion."""
import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

from track1.arm_spec import COURSE_URDF, JOINT_NAMES
from track1.front_policy import read_cameras
from track1.rollout_media import RolloutMedia
from .env import SpellConfig, SpellEnv
from .policy import SpellPolicy


def attempt(env, policy, seed, media_dir=None):
    obs, initial = env.reset(seed=seed)
    rgb = env.render()
    media = RolloutMedia(env, media_dir) if media_dir else None
    final = initial
    phase = "read"
    started = perf_counter()
    def observe():
        return read_cameras(env, "front", "wrist")

    for w in policy.phases(rgb, obs["prompt"], observe, lambda: obs["state"]["right_arm"]):
        phase = w.phase
        for _ in range(w.steps):
            obs, _, terminated, truncated, final = env.step(w.target)
            if media:
                media.record()
            if terminated or truncated:
                break
        if terminated or truncated:
            break
    elapsed = perf_counter() - started
    if media:
        media.finish()
    incorrect = [k for k, v in final["tiles"].items() if not v["correct"]]
    outcome = policy.stop
    if env.steps >= env.config.max_steps and not final["success"]:
        outcome = "timeout"
    elif final["success"]:
        outcome = "success"
    elif policy.stop == "completed":
        outcome = "placement" if incorrect else "not_parked_or_unsettled"
    actual = "".join(sorted(env.start, key=lambda k: env.start[k][1]))
    return dict(seed=seed, prompt=obs["prompt"], word=initial["word"], actual=actual,
                initial_xy={k: v.tolist() for k, v in env.start.items()}, initial_yaw_deg=env.start_yaw,
                frame_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                read=policy.reading, estimated_yaw_deg=policy.headings,
                planned=policy.plan_word, source_indices=policy.order,
                steps=env.steps, elapsed_s=elapsed, last_phase=phase, outcome=outcome, trace=policy.trace,
                incorrect=incorrect, **{k: final[k] for k in ("success", "parked", "tiles")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("infer", "prompt", "transfer", "anagram"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--render-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--urdf", type=Path, default=COURSE_URDF)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scatter", action="store_true", help="Sample separated positions in 2D")
    parser.add_argument("--blocks", choices=("classic", "course"), default="classic",
                        help="Blue grid letters or painted blocks inspired by Figure 3")
    parser.add_argument("--blur", type=float, default=0., help="Gaussian sensor blur sigma in pixels (0–10)")
    parser.add_argument("--orientation", choices=("axis", "follow", "straighten"), default="straighten",
                        help="Ignore rotation, follow the detected heading, or turn each letter upright")
    parser.add_argument("--yaw", type=float, default=0., help="Uniform initial rotation ±degrees (0–40)")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds")
    if not set(args.render_seeds) <= set(args.seeds):
        parser.error("Include all render seeds in --seeds")
    args.out.mkdir(parents=True)
    config = SpellConfig(scatter=args.scatter, yaw_deg=args.yaw, blocks=args.blocks, blur_px=args.blur,
                         max_steps=1400 if args.mode == "anagram" else 1050)
    env = SpellEnv(args.mode, config, render_mode="rgb_array", urdf=args.urdf)
    try:
        camera = env.cameras["front"]
        k, ext = camera.get_intrinsic_matrix(), camera.get_extrinsic_matrix()
        wrist = env.cameras["wrist"].get_intrinsic_matrix()
        policy = SpellPolicy(env.urdf, env.action_space.low, env.action_space.high, k, ext, wrist, args.blocks)
        policy.orientation = args.orientation
        rows = []
        for seed in args.seeds:
            media = args.out / f"seed_{seed}" if seed in args.render_seeds else None
            row = attempt(env, policy, seed, media)
            rows.append(row)
            print(seed, row["read"], row["planned"], row["outcome"], row["incorrect"], flush=True)
        total = sum(r["success"] for r in rows)
        summary = dict(mode=args.mode, config=asdict(env.config), joint_order=JOINT_NAMES,
                       orientation=policy.orientation,
                       policy="SpellPolicy/CameraStack", wrist_intrinsics=wrist.tolist(),
                       wrist_from_tip=policy.wrist_from_tip.tolist(),
                       urdf_sha256=hashlib.sha256(env.urdf.read_bytes()).hexdigest(),
                       python=platform.python_version(), platform=platform.platform(),
                       versions={n: version(n) for n in ("sapien", "numpy", "scipy", "gymnasium", "Pillow")},
                       intrinsics=k.tolist(), extrinsics=ext.tolist(), attempts=rows,
                       success_count=total, attempt_count=len(rows), success_rate=total/len(rows))
        (args.out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"{total}/{len(rows)} succeeded")
    finally:
        env.close()


if __name__ == "__main__":
    main()
