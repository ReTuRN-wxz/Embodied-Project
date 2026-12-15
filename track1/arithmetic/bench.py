"""Isolated two-arm feasibility bench, separate from scored arithmetic episodes."""
import gymnasium as gym
import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from track1.lift import TabletopEnv
from track1.front_policy import front_calibration
from track1.spell import PARK
from track1.spell.env import SpellConfig, SpellEnv
from track1.spell.paint import BACK
from .motion import Motion

LEFT_PARK = PARK.copy()
LEFT_PARK[0] *= -1
FRONT = np.array([.260, .197, .407])
CENTER = np.array([.232, .179])
BASE_SPACING = .358


class Bench(TabletopEnv):
    """Same base spacing and arm ordering as Sort. No automatic success signal."""
    def __init__(self, budget=4000):
        self.materials = {}
        super().__init__(SpellConfig(max_steps=budget, blocks="course"), render_mode="rgb_array")
        self.home_action = np.r_[LEFT_PARK, PARK]

    def _arm_origins(self):
        return {"left": np.array([0., BASE_SPACING, 0.]), "right": np.zeros(3)}

    def controller(self):
        return Motion(self.urdf, self.action_space.low[6:], self.action_space.high[6:],
                      *front_calibration(self), self.cameras["right_wrist"].get_intrinsic_matrix())

    def _build_cameras(self):
        super()._build_cameras()
        camera = self.cameras["front"]
        camera.set_local_pose(sapien.Pose(FRONT, [0., 2**-.5, 0., -2**-.5]))
        camera.set_perspective_parameters(.01, 5., 570.2174, 570.1797, 327.4598, 260.8364, 0.)
        # External recording view only. Never exposed through render_cameras.
        self.recorder = self.scene.add_camera("overview", 640, 480, np.deg2rad(54), .01, 5.)
        eye = np.array([.74, .179, .43])
        forward = np.array([.117, .179, .153]) - eye
        forward /= np.linalg.norm(forward)
        left = np.array([0., -1., 0.])
        rot = Rotation.from_matrix(np.column_stack([forward, left, np.cross(forward, left)]))
        self.recorder.set_local_pose(sapien.Pose(eye, rot.as_quat(scalar_first=True)))

    def overview(self):
        self.scene.update_render()
        self.recorder.take_picture()
        rgb = self.recorder.get_picture("Color")[..., :3]
        return (np.clip(rgb, 0, 1)*255).astype(np.uint8)

    def _build_cubes(self):
        self.blocks = {}

    def _reset_cubes(self, options):
        for actor, _ in self.blocks.values():
            self.scene.remove_actor(actor)
        self.blocks.clear()
        for side, robot in self.robots.items():
            robot.set_qpos(LEFT_PARK if side == "left" else PARK)
            robot.set_qvel(np.zeros(6))

    def reset(self, *, seed=None, options=None):
        # Reset directly to the two park poses without sweeping through the drop volume.
        gym.Env.reset(self, seed=seed)
        self._reset_cubes(options or {})
        self._targets = self.home_action.copy()
        self._set_targets(self._targets)
        self.steps = self._held_steps = 0
        self._done = False
        return self._observation(), {}

    def add(self, letter, xyz, quat=(1., 0., 0., 0.), back=None):
        actor, body = SpellEnv._block(self, letter, xyz[:2], 0., back=BACK[letter] if back is None else back)
        actor.set_pose(sapien.Pose(xyz, quat))
        self.blocks[letter] = actor, body

    def _diagnostics(self):
        return {}

    @staticmethod
    def _satisfies_task(info):
        return False
