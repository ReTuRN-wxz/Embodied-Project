"""Compare RGB Stack snapshots on identical starts, recording both stopping rules."""
import csv
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
source, output, *groups = sys.argv[1:]
sys.path.insert(0, str(Path(source).resolve()))
from track1 import front_policy as fp
from track1.stack import StackConfig, StackEnv

urdf = root / "track1_details/track1_reference_scripts/assets/SO101/so101.urdf"


def attempt(env, policy, seed, torque):
    _, start = env.reset(seed=seed)
    first = 0
    last = "plan"
    lift_tilt = None
    release_mm = None
    info = start
    for w in policy.phases(lambda: fp.read_cameras(env, "front", "wrist")):
        last = w.phase
        if last == "release":
            release_mm = info["center_error_m"] * 1000
        for _ in range(w.steps):
            _, _, done, truncated, info = env.step(w.target)
            if done:
                first = first or env.steps
                env._done = False  # Continue to the final frame as in collect.py
            if truncated or env.steps >= env.config.max_steps:
                break
        if last == "lift":
            lift_tilt = info["max_tilt_deg"]
        if env.steps >= env.config.max_steps:
            break
    return dict(torque=torque, seed=seed, first_step=first, final=int(info["success"]),
                mm=info["center_error_m"] * 1000, steps=env.steps, last=last,
                lift_tilt=lift_tilt, before_open_mm=release_mm,
                rx=start["red_position_m"][0], ry=start["red_position_m"][1],
                gx=start["green_position_m"][0], gy=start["green_position_m"][1])


with open(output, "x", newline="") as stream:
    writer = None
    for group in groups:
        torque, lo, hi = group.split(",")
        torque = float(torque)
        config = replace(StackConfig(), max_steps=700)
        if hasattr(config, "gripper_torque_limit_nm"):
            config = replace(config, gripper_torque_limit_nm=torque)
        env = StackEnv(config, urdf=urdf, render_mode="rgb_array")
        try:
            if not hasattr(config, "gripper_torque_limit_nm") and torque != .16:
                env.joints[-1].set_drive_properties(stiffness=2, damping=.12, force_limit=torque)
            policy = fp.CameraStack(env.urdf, env.action_space.low, env.action_space.high,
                                    *fp.front_calibration(env), env.cameras["wrist"].get_intrinsic_matrix())
            rows = []
            for seed in range(int(lo), int(hi) + 1):
                row = attempt(env, policy, seed, torque)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
            print(group, len(rows), "first by 420", sum(0 < r["first_step"] <= 420 for r in rows),
                  "final", sum(r["final"] for r in rows), "median mm", median(r["mm"] for r in rows),
                  flush=True)
        finally:
            env.close()
