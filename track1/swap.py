"""Two SO-101 arms exchanging the original, unmarked positions of two cubes."""

from dataclasses import dataclass

import numpy as np

from track1.arm_spec import HOME
from track1.sort import SortConfig, SortEnv


# Turn away from the shared corridor before the next arm enters.
PARK = np.tile(HOME, 2)
PARK[0], PARK[6] = -0.50, 0.50


@dataclass(frozen=True)
class SwapConfig(SortConfig):
    max_steps: int = 1900
    success_hold_steps: int = 30
    tolerance_m: float = 0.010
    # Two disjoint bands in the common workspace, relative to its midline.
    start_x_m: tuple[float, float] = (0.170, 0.230)
    lateral_offset_m: tuple[float, float] = (0.035, 0.060)
    gripper_torque_limit_nm: float = 0.16


class SwapEnv(SortEnv):
    def __init__(self, config=SwapConfig(), **kwargs):
        super().__init__(config, **kwargs)
        # Sort overrides the gripper drive. Apply the actual Swap limit here.
        for robot in self.robots.values():
            robot.active_joints[-1].set_drive_properties(
                stiffness=4, damping=0.20, force_limit=config.gripper_torque_limit_nm,
            )

    def _reset_cubes(self, options):
        self.starts = None
        self.contact_seen = False
        if options:
            raise ValueError("Swap accepts seeded starts only")
        middle = np.mean(self.region_y["middle"])
        for color, sign in (("red", 1), ("green", -1)):
            xy = np.array([self.np_random.uniform(*self.config.start_x_m),
                           middle + sign * self.np_random.uniform(*self.config.lateral_offset_m)])
            self._reset_cube(*self.cubes[color], xy)

    def _advance_physics(self):
        # A transient contact can disappear between two 30 Hz observations.
        for _ in range(self.config.substeps):
            self.scene.step()
            for pair in self._active_contacts():
                if (any(n.startswith("left_") for n in pair)
                        and any(n.startswith("right_") for n in pair)):
                    self.contact_seen = True

    def _diagnostics(self):
        info = super()._diagnostics()
        if self.starts is None:
            self.starts = {c: s["position_m"][:2].copy() for c, s in info["cubes"].items()}
        for color, other in (("red", "green"), ("green", "red")):
            cube = info["cubes"][color]
            error = float(np.linalg.norm(cube["position_m"][:2] - self.starts[other]))
            cube.pop("grasped")  # Sort assigns a fixed gripper to each color.
            cube.update(target=self.starts[other].copy(), error_m=error,
                        in_target=error <= self.config.tolerance_m)
        self.contact_seen |= info["arm_contact"]
        info["contact_seen"] = self.contact_seen
        info["parked"] = bool(np.max(np.abs(
            np.concatenate([r.get_qpos() for r in self.robots.values()]) - PARK
        )) < .025)
        return info

    @staticmethod
    def _satisfies_task(info):
        return info["parked"] and not info["contact_seen"] and SortEnv._satisfies_task(info)
