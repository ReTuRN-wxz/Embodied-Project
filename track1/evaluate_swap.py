"""Evaluate sequential dual-arm Swap on the SAPIEN tabletop."""
import argparse
from dataclasses import asdict
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from track1.front_policy import front_calibration, read_cameras
from track1.swap import SwapConfig, SwapEnv
from track1.swap_policy import CameraSwap, MODES


def run_attempt(env, policy, seed, record=None):
    _, info = env.reset(seed=seed)
    initial = {c: s["position_m"][:2].tolist() for c, s in info["cubes"].items()}
    last = env.home_action.copy()
    status = None
    for wp in policy.phases(lambda: read_cameras(env, *getattr(policy, "views", ("front",)))):
        side, _ = wp.phase.split("_", 1)
        other = policy.slices["left" if side == "right" else "right"]
        if not np.array_equal(last[other], wp.target[other]):
            raise RuntimeError("An inactive arm received a changed target")
        last = wp.target
        for _ in range(wp.steps):
            _, _, done, timeout, info = env.step(wp.target)
            if record is not None and env.steps % 3 == 0:
                record(env, policy, wp.phase)
            if info["contact_seen"] or done or timeout:
                status = "contact" if info["contact_seen"] else "success" if done else "timeout"
                break
        if status:
            break
    if status is None and policy.status == "complete":
        status = "outside_tolerance" if any(
            not s["in_target"] for s in info["cubes"].values()
        ) else "not_settled"
    return dict(seed=seed, estimated_m={c: xy.tolist() for c, xy in policy.starts.items()},
                initial_m=initial, steps=env.steps, success=info["success"],
                status=status or policy.status, transfers=policy.events,
                final_m={c: s["position_m"].tolist() for c, s in info["cubes"].items()},
                error_mm={c: round(1000*s["error_m"], 3) for c, s in info["cubes"].items()},
                arm_contact=info["contact_seen"], parked=info["parked"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--mode", choices=MODES, default="feedback")
    parser.add_argument("--torque", type=float, default=SwapConfig.gripper_torque_limit_nm)
    parser.add_argument("--right-x-bias-mm", type=float, default=0.)
    parser.add_argument("--video", action="store_true", help="Render each attempt to MP4 (requires av)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use unique nonnegative seeds")
    if not np.isfinite(args.right_x_bias_mm) or not np.isfinite(args.torque) or args.torque <= 0:
        parser.error("Use a finite calibration bias and positive torque limit")
    args.out.mkdir(parents=True)
    env = SwapEnv(SwapConfig(gripper_torque_limit_nm=args.torque), render_mode="rgb_array")
    origins = {s: p.copy() for s, p in env.arm_origins.items()}
    origins["right"][0] += .001 * args.right_x_bias_mm
    policy = CameraSwap(env.urdf, env.action_space.low, env.action_space.high,
                        *front_calibration(env), origins, args.mode)
    attempts = []
    for seed in args.seeds:
        video = None
        if args.video:
            from track1.swap_video import SwapVideo
            video = SwapVideo(args.out / f"seed_{seed}.mp4", seed)
        try:
            result = run_attempt(env, policy, seed, video)
            if video:
                video(env, policy, "final_result", result)
        finally:
            if video:
                video.close()
        attempts.append(result)
        print(seed, result["status"], result["steps"], result["error_mm"], flush=True)
    count = sum(row["success"] for row in attempts)
    print(f"{count}/{len(attempts)}")
    report = dict(config=asdict(env.config), mode=args.mode, successes=count,
                  success_rate=count / len(attempts), right_x_bias_mm=args.right_x_bias_mm,
                  contact_attempts=sum(a["arm_contact"] for a in attempts),
                  versions={name: version(name) for name in ("sapien", "numpy", "scipy", "gymnasium")},
                  calibration=[m.tolist() for m in front_calibration(env)],
                  assumed_origins_m={s: p.tolist() for s, p in origins.items()}, attempts=attempts)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
