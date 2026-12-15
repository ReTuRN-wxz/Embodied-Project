"""Measure the December 5 Stack pose error without feeding diagnostics to control."""
import csv
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
source, output = sys.argv[1:]
sys.path.insert(0, str(Path(source).resolve()))
from track1 import front_policy as fp
from track1.stack import StackEnv

urdf = root / "track1_details/track1_reference_scripts/assets/SO101/so101.urdf"


class Observer(fp.CameraStack):
    def _read_held(self, reading, tip, offset):
        pose = super()._read_held(reading, tip, offset)
        # This controller reads the held pose after lift, carry and lowering.
        name = ("lift", "carry", "lower")[len(self.samples)]
        actual = self.scene_env.red.pose.to_transformation_matrix()
        self.samples.append((name, pose, actual, tip))
        return pose


def measure(env, policy, seed, torque):
    env.reset(seed=seed)
    policy.samples = []
    row = dict(seed=seed, torque=torque, bias_mm=1000 * policy.placement_bias_m)
    for w in policy.phases(lambda: fp.read_cameras(env, "front", "wrist")):
        for _ in range(w.steps):
            _, _, done, truncated, info = env.step(w.target)
            if done:
                env._done = False
            assert not truncated
        if w.phase in {"close", "lift", "carry", "lower"}:
            row[w.phase + "_tilt"] = info["max_tilt_deg"]
        if w.phase in {"lower", "release", "retreat"}:
            green = info["green_position_m"][:2]
            delta = info["red_position_m"][:2] - green
            row[w.phase + "_radial_mm"] = 1000 * delta.dot(green) / np.linalg.norm(green)
    for name, estimate, actual, tip in policy.samples:
        row[name + "_xyz_error_mm"] = 1000 * np.linalg.norm(estimate[:3, 3] - actual[:3, 3])
        if name == "carry":
            offset = np.linalg.solve(tip, actual)
        if name == "lower":
            row["carry_to_lower_slip_mm"] = 1000 * np.linalg.norm((tip @ offset - actual)[:3, 3])
    row["final_mm"] = info["center_error_m"] * 1000
    return row


with open(output, "x", newline="") as file:
    writer = None
    for torque, bias in ((.16, .002), (.48, .002), (.48, 0.), (.16, 0.)):
        env = StackEnv(urdf=urdf, render_mode="rgb_array")
        try:
            env.joints[-1].set_drive_properties(stiffness=2, damping=.12, force_limit=torque)
            policy = Observer(env.urdf, env.action_space.low, env.action_space.high,
                              *fp.front_calibration(env), env.cameras["wrist"].get_intrinsic_matrix())
            policy.scene_env = env
            policy.placement_bias_m = bias
            for seed in [*range(100, 120), *range(900, 940)]:
                row = measure(env, policy, seed, torque)
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
        finally:
            env.close()
