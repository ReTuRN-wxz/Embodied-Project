"""Matched, seeded Swap stress trials. Run with python -m track1.swap_trials."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from track1.evaluate_swap import run_attempt
from track1.front_policy import front_calibration
from track1.swap import SwapEnv
from track1.swap_policy import CameraSwap


@dataclass(frozen=True)
class Stress:
    yaw_deg: float = 0.
    torque: float = .16
    shift_px: tuple = (0, 0)
    base_mm: float = 0.
    base_deg: float = 0.
    friction: float = 1.15
    delay: int = 0
    gain: float = 1.
    radial: float = 0.


SUITE = dict(nominal=Stress(), rotated=Stress(yaw_deg=15),
             weak=Stress(torque=.12), torque32=Stress(torque=.32),
             torque48=Stress(torque=.48), torque64=Stress(torque=.64),
             horizontal=Stress(shift_px=(4, 0)), vertical=Stress(shift_px=(0, 4)),
             diagonal=Stress(shift_px=(-2, -2)), bases=Stress(base_mm=3, base_deg=1),
             optics=Stress(gain=.75, radial=-.18),
             combined=Stress(yaw_deg=15, shift_px=(-2, -2), base_mm=2, base_deg=.5,
                             friction=.85, delay=2, gain=.80, radial=-.12))


class TrialEnv(SwapEnv):
    def configure(self, stress):
        self.stress = stress
        self.pending = deque(self.home_action.copy() for _ in range(stress.delay))
        for robot in self.robots.values():
            robot.active_joints[-1].set_drive_properties(
                stiffness=4, damping=.20, force_limit=stress.torque)
        for _, body in self.cubes.values():
            for shape in body.collision_shapes:
                shape.physical_material = sapien.physx.PhysxMaterial(
                    stress.friction, stress.friction, 0.)
        self.map = None
        if stress.radial:
            # Project the pinhole rendering into a synthetic distorted image.
            import cv2
            k, _ = front_calibration(self)
            xy = np.indices((480, 640), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
            self.map = cv2.undistortPoints(
                xy.reshape(-1, 1, 2), k, np.array([stress.radial, 0, 0, 0, 0]), P=k
            ).reshape(xy.shape)

    def _reset_cubes(self, options):
        super()._reset_cubes(options)
        self.yaw = self.np_random.uniform(-1, 1, 2) * self.stress.yaw_deg
        for (cube, _), angle in zip(self.cubes.values(), self.yaw, strict=True):
            q = Rotation.from_euler("z", angle, degrees=True).as_quat(scalar_first=True)
            cube.set_pose(sapien.Pose(cube.pose.p, q))

    def step(self, action):
        self.pending.append(action.copy())
        return super().step(self.pending.popleft())

    def render_cameras(self, *views):
        images = super().render_cameras(*views)
        if "front" in images:
            rgb = images["front"]
            if self.map is not None:
                import cv2
                rgb = cv2.remap(rgb, self.map, None, cv2.INTER_LINEAR)
            if self.stress.gain != 1.:
                rgb = (rgb * np.float32(self.stress.gain)).astype(np.uint8)
            images["front"] = rgb
        return images


def evaluate(env, version, condition, seed, video=None):
    stress = SUITE[condition]
    env.configure(stress)
    k, ex = front_calibration(env)
    k = k.astype(float)
    k[:2, 2] += stress.shift_px
    origins = {s: p.copy() for s, p in env.arm_origins.items()}
    # Actual right base perturbation. The policy receives only nominal poses.
    env.robots["right"].set_root_pose(sapien.Pose(
        [stress.base_mm / 1000, 0., 0.],
        Rotation.from_euler("z", stress.base_deg, degrees=True).as_quat(scalar_first=True)))
    args = env.urdf, env.action_space.low, env.action_space.high, k, ex, origins
    if version == "v1":
        policy = CameraSwap(*args)
    else:
        from track1.swap_v2 import SwapV2
        wrists = {s: dict(wrist_K=env.cameras[s+"_wrist"].get_intrinsic_matrix())
                  for s in origins}
        policy = SwapV2(*args, wrists=wrists, distortion=[stress.radial, 0, 0, 0, 0] if stress.radial else None)
    start = time.perf_counter()
    result = run_attempt(env, policy, seed, video)
    result.update(version=version, condition=condition, yaw_deg=env.yaw.tolist(),
                  elapsed_s=time.perf_counter()-start,
                  by_45s=result["success"] and result["steps"] <= 1350)
    if video:
        video(env, policy, "final_result", result)
    return result


def batch(job):
    global scene
    if "scene" not in globals():
        scene = TrialEnv(render_mode="rgb_array")
    version, condition, seeds, directory, movie = job
    for seed in seeds:
        video = None
        if movie:
            from track1.swap_video import SwapVideo
            video = SwapVideo(directory / f"{condition}-{seed}.mp4", seed)
        try:
            row = evaluate(scene, version, condition, seed, video)
        finally:
            if video:
                video.close()
        (directory / f"{condition}-{seed}.json").write_text(json.dumps(row, indent=2))
        print(condition, seed, row["status"], row["steps"], row["error_mm"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("v1", "v2"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", choices=tuple(SUITE), default=list(SUITE))
    parser.add_argument("--start", type=int, default=8100)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--video", action="store_true")
    a = parser.parse_args()
    if min(a.count, a.workers) < 1 or a.start < 0 or len(set(a.conditions)) != len(a.conditions):
        parser.error("Use distinct conditions, nonnegative seeds and positive counts")
    a.out.mkdir(parents=True)
    (a.out / "settings.json").write_text(json.dumps(dict(
        version=a.version, start=a.start, count=a.count, workers=a.workers,
        suite={c:asdict(SUITE[c]) for c in a.conditions}), indent=2))
    seeds = list(range(a.start, a.start+a.count))
    jobs = [(a.version, c, seeds[i:i+4], a.out, a.video)
            for c in a.conditions for i in range(0, a.count, 4)]
    if a.workers == 1:
        for job in jobs:
            batch(job)
    else:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(batch, jobs))


if __name__ == "__main__":
    main()
