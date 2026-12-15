"""Gymnasium spelling task. Only this module and the scorer know the true letters."""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import sapien
from PIL import Image, ImageFilter

from track1.arm_spec import CUBE_HALF, GRIPPER_LINKS
from track1.lift import LiftConfig, TabletopEnv
from . import ANAGRAMS, FOUR_GOALS, GOALS, INFER, PAIRS, PARK, PITCH, TRANSFER, WORDS, stencil


@dataclass(frozen=True)
class SpellConfig(LiftConfig):
    max_steps: int = 1050
    success_hold_steps: int = 15
    gripper_torque_limit_nm: float = .48
    tolerance_m: float = .012
    yaw_limit_deg: float = 20.
    tilt_limit_deg: float = 8.
    scatter: bool = False
    yaw_deg: float = 0.
    blocks: str = "classic"
    blur_px: float = 0.


class SpellEnv(TabletopEnv):
    def __init__(self, mode="infer", config=None, **kwargs):
        if mode not in ("infer", "prompt", "transfer", "anagram"):
            raise ValueError("Unknown spelling mode")
        self.goals = FOUR_GOALS if mode == "anagram" else GOALS
        if config is None:
            config = SpellConfig(max_steps=350 * len(self.goals))
        if not 0 <= config.yaw_deg <= 40:
            raise ValueError("Expected initial yaw range between 0 and 40 degrees")
        if config.blocks not in ("classic", "course") or not 0 <= config.blur_px <= 10:
            raise ValueError("Expected classic or course blocks and 0–10 px of blur")
        self.materials = {}
        self.mode = mode
        super().__init__(config, **kwargs)
        self.home_action = PARK.copy()
        self.observation_space["prompt"] = gym.spaces.Text(
            max_length=60, charset="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .")

    def _front_view(self):
        return np.array([.375, 0., .40]), np.array([.232, 0., .012]), 37

    def render_cameras(self, *views):
        images = super().render_cameras(*views)
        if self.config.blur_px:
            # Fixed simulated point spread in sensor pixels, including wrist feedback.
            blur = ImageFilter.GaussianBlur(self.config.blur_px)
            images = {name: np.array(Image.fromarray(rgb).filter(blur)) for name, rgb in images.items()}
        return images

    def _build_table(self):
        builder = self.scene.create_actor_builder()
        half = [.300, .591, .020]
        builder.add_box_collision(half_size=half)
        if self._has_visuals:
            builder.add_box_visual(half_size=half, material=[.71, .69, .61])
        builder.set_initial_pose(sapien.Pose([.27, .478, -.020]))
        builder.build_static(name="table")

    def _build_cubes(self):
        self.blocks = {}
        if self._has_visuals:
            markers = self.scene.create_actor_builder()
            for x, y in self.goals:
                for sign in (-1, 1):
                    for dx, dy in ((sign * .022, 0.), (0., sign * .022)):
                        markers.add_box_visual(
                            pose=sapien.Pose([x + dx, y + dy, .0004]),
                            half_size=[.001 if dx else .023, .001 if dy else .023, .0002],
                            material=[.92, .35, .04])
            markers.build_static(name="word_slots")

    def _block(self, letter, xy, yaw_deg, *, back=None):
        builder = self.scene.create_actor_builder()
        builder.add_box_collision(half_size=[CUBE_HALF]*3, density=500,
                                  material=sapien.physx.PhysxMaterial(1.15, 1., 0.))
        if self._has_visuals and self.config.blocks == "classic":
            builder.add_box_visual(half_size=[CUBE_HALF]*3, material=[.15, .19, .24])
            builder.add_box_visual(pose=sapien.Pose([0., 0., .0151]),
                                   half_size=[.0149, .0149, .0001], material=[.025, .16, .85])
            for row, col in np.argwhere(stencil(letter)):
                builder.add_box_visual(
                    pose=sapien.Pose([(row - 3)*PITCH, (col - 2)*PITCH, .0153]),
                    half_size=[PITCH/2, PITCH/2, .0001], material=[1., 1., 1.])
        half = np.deg2rad(yaw_deg) / 2
        pose = sapien.Pose([*xy, CUBE_HALF + .0001], [np.cos(half), 0., 0., np.sin(half)])
        if self._has_visuals and self.config.blocks == "course":
            from .paint import build_painted
            actor = build_painted(builder, self.scene, letter, pose, self.materials, back=back)
        else:
            builder.set_initial_pose(pose)
            actor = builder.build(name="tile_" + letter)
        return actor, actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)

    def reset(self, *, seed=None, options=None):
        # Adjacent even/odd prompt seeds share an identical scene.
        self.episode = seed
        if self.mode != "infer" and seed is not None:
            seed //= 2
        super().reset(seed=seed, options=options)
        self.robot.set_qpos(PARK)
        self.robot.set_qvel(np.zeros(6))
        for _ in range(self.config.substeps * 4):
            self.scene.step()
        return self._observation(), self._diagnostics()

    def _positions(self, rng, count):
        if not self.config.scatter:
            return [np.array([.188, y]) + rng.uniform(-.005, .005, 2)
                    for y in np.linspace(-.082, .082, count)]
        # Draw whole layouts to avoid biasing the first letter toward the center.
        for _ in range(10000):
            points = rng.uniform([.164, -.089], [.218, .105], (count, 2))
            distances = np.linalg.norm(points[:, None] - points, axis=2)
            if np.min(distances[np.triu_indices(count, 1)]) >= .053:
                return points
        raise RuntimeError("Could not sample separated letter blocks")

    def _reset_cubes(self, options):
        for actor, _ in self.blocks.values():
            self.scene.remove_actor(actor)
        self.blocks.clear()
        rng = self.np_random
        episode = self.episode if self.episode is not None else int(rng.integers(2**31))
        if self.mode == "infer":
            self.word = WORDS[episode % len(WORDS)]
            self.prompt = INFER
            letters = sorted(self.word)
        else:
            pairs = {"prompt": PAIRS, "transfer": TRANSFER, "anagram": ANAGRAMS}[self.mode]
            pair = pairs[(episode // 2) % len(pairs)]
            self.word = pair[episode % 2]
            self.prompt = f"Spell {self.word}."
            letters = sorted(set("".join(pair)))
        rng.shuffle(letters)
        self.start = dict(zip(letters, self._positions(rng, len(letters)), strict=True))
        self.start_yaw = {}
        for letter, xy in self.start.items():
            angle = self.config.yaw_deg
            self.start_yaw[letter] = float(rng.uniform(-angle, angle)) if angle else 0.
            self.blocks[letter] = self._block(letter, xy, self.start_yaw[letter])

    def _observation(self):
        return dict(super()._observation(), prompt=self.prompt)

    def _diagnostics(self):
        contacts = set(self._active_contacts())
        slots = dict(zip(self.word, self.goals, strict=True))
        tiles = {}
        for letter, (actor, body) in self.blocks.items():
            pose = actor.pose
            matrix = pose.to_transformation_matrix()
            tilt = float(np.degrees(np.arccos(np.clip(matrix[2, 2], -1., 1.))))
            yaw = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
            goal = slots.get(letter, self.start[letter])
            error = float(np.linalg.norm(goal - pose.p[:2]))
            stable = (frozenset((actor.name, "table")) in contacts
                      and not any(frozenset((actor.name, jaw)) in contacts for jaw in GRIPPER_LINKS)
                      and np.linalg.norm(body.linear_velocity) < .015
                      and np.linalg.norm(body.angular_velocity) < .20)
            # A spare should stay as found, including its initial orientation.
            target_yaw = 0. if letter in slots else self.start_yaw[letter]
            yaw_error = abs((yaw - target_yaw + 180) % 360 - 180)
            ok = (error <= self.config.tolerance_m and tilt <= self.config.tilt_limit_deg
                  and yaw_error <= self.config.yaw_limit_deg and stable)
            tiles[letter] = dict(xy=pose.p[:2].tolist(), error_mm=error*1000, yaw=yaw,
                                 tilt=tilt, stable=bool(stable), correct=bool(ok))
        parked = bool(np.max(np.abs(self.robot.get_qpos() - PARK)) < .08)
        return dict(tiles=tiles, parked=parked, word=self.word,
                    success=self._held_steps >= self.config.success_hold_steps)

    @staticmethod
    def _satisfies_task(info):
        return info["parked"] and all(tile["correct"] for tile in info["tiles"].values())
