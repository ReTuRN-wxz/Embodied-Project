"""Log the visual pseudo-label separately from simulator evaluation metrics."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from track1 import front_policy as fp
from track1.lift import COURSE_URDF
from track1.stack import StackConfig, StackEnv
import numpy as np


class TestEnv(StackEnv):
    """Optional stress fixture. Preserve all initial XY draws and scoring."""

    def __init__(self, *args, random_yaw_deg=0., **kwargs):
        self.random_yaw_deg = random_yaw_deg
        super().__init__(*args, **kwargs)

    def _reset_cubes(self, options):
        super()._reset_cubes(options)
        if self.random_yaw_deg:
            for cube in (self.red, self.green):
                half = np.deg2rad(self.np_random.uniform(-self.random_yaw_deg, self.random_yaw_deg)) * .5
                pose = cube.pose
                pose.q = [np.cos(half), 0., 0., np.sin(half)]
                cube.set_pose(pose)


def collect(env, policy, seed, trace=False):
    env.reset(seed=seed)
    row = dict(seed=seed, retries=0, first=False, last="plan")
    inspect = fp.inspect_stack

    def record(*args):
        row["verdict"] = inspect(*args)
        if getattr(policy, "last_alignment", None) and "delta_mm" in row["verdict"]:
            row["verdict"]["alignment"] = policy.last_alignment
        return row["verdict"]

    with patch.object(fp, "inspect_stack", record):
        for w in policy.phases(lambda: fp.read_cameras(env, "front", "wrist")):
            row["last"] = w.phase
            row["retries"] += int(w.phase == "reseat_close")
            for _ in range(w.steps):
                _, _, done, truncated, info = env.step(w.target)
                # Finish retreat even if a transient stack satisfied the evaluator.
                if done:
                    env._done = False
                if truncated or env.steps >= env.config.max_steps:
                    break
            if trace:
                row.setdefault("stages", []).append(dict(
                    phase=w.phase, step=env.steps, q=env.robot.get_qpos().tolist(),
                    red=env.red.pose.p.tolist(), green=env.green.pose.p.tolist(),
                    rotation=env.red.pose.q.tolist(), grasp=bool(info["grasped"]),
                    contact=bool(info["stack_contact"]), gap=info["vertical_gap_m"]))
            if not w.phase.startswith("reseat"):
                row.update(first=bool(info["success"]), first_mm=info["center_error_m"] * 1000)
            if env.steps >= env.config.max_steps:
                break
    info = env._diagnostics()
    row.update(final=bool(info["success"]), final_mm=info["center_error_m"] * 1000, steps=env.steps)
    if hasattr(policy, "front_shift_px"):
        row["front_shift_px"] = policy.front_shift_px.tolist()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("seeds", nargs="+", type=int)
    parser.add_argument("--urdf", type=Path, default=COURSE_URDF)
    parser.add_argument("--yaw", type=float, default=0., help="Independent uniform yaw range ±degrees")
    parser.add_argument("--torque", type=float, default=.64)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--cross-view", action="store_true")
    parser.add_argument("--principal-offset", nargs=2, type=float, default=(0.,0.),
                        help="Add a front principal point error in pixels for stress testing")
    parser.add_argument("--calibrate", action="store_true",
                        help="Collect uncompensated placement observations")
    args = parser.parse_args()
    if not 0 <= args.yaw <= 45 or not 0 < args.torque <= .64:
        parser.error("Expected yaw in [0,45] and simulated torque in (0,0.64]")
    if args.output.exists() or len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected a new output file and unique seeds")
    config = StackConfig(gripper_torque_limit_nm=args.torque)
    env = TestEnv(config, urdf=args.urdf, render_mode="rgb_array", random_yaw_deg=args.yaw)
    k, extrinsics = fp.front_calibration(env)
    k = k.copy()
    k[:2, 2] += args.principal_offset
    policy = fp.CameraStack(env.urdf, env.action_space.low, env.action_space.high,
                            k, extrinsics, env.cameras["wrist"].get_intrinsic_matrix())
    policy.cross_view_calibration = args.cross_view
    if args.calibrate:
        policy.release_drift = (0., 0., 0.)
    try:
        rows = [collect(env, policy, seed, args.trace) for seed in args.seeds]
        args.output.write_text(json.dumps(rows, indent=2))
    finally:
        env.close()
