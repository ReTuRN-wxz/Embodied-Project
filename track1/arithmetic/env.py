"""Private task generator and physics scorer. The agent sees one word at a time."""
import numpy as np

from track1.arm_spec import GRIPPER_LINKS
from track1.lift import TabletopEnv
from track1.spell import PARK
from track1.spell.env import SpellConfig, SpellEnv
from track1.spell.paint import BACK
from . import BANK, SLOTS, XY, calculate, feasible


SUITES = {
    "words": ("HUNTIEBF", ("HUNT", "HINT", "TENT")),
    "compare": ("SKIHETAB", ("SKI", "HIKE", "TAKE")),
    "add": ("TIMEASOB", ("TIME", "TAME", "TOMB")),
}

LAYOUTS = ("grid", "scatter", "occupied", "crowded", "pairs")


class ArithmeticEnv(SpellEnv):
    def __init__(self, suite="words", mapping="course", budget=48000, blur=0., *,
                 letters=None, words=None, layout="grid", **kwargs):
        if layout not in LAYOUTS:
            raise ValueError("Unknown layout")
        self.layout = layout
        self.letters, self.words = SUITES[suite]
        if letters is not None:
            self.letters = letters
        if words is not None:
            self.words = tuple(words)
        if (len(self.letters) != len(BANK) or len(set(self.letters)) != len(BANK)
                or not set(self.letters) <= BACK.keys() or not self.words
                or any(not 1 <= len(w) <= 60 or not set(w) <= set(self.letters) for w in self.words)):
            raise ValueError("Use eight distinct uppercase letters and words from that inventory")
        self.mapping = mapping
        if mapping not in ("course", "shuffle") or budget <= 0:
            raise ValueError("Expected course or shuffle and a positive step budget")
        config = SpellConfig(max_steps=budget, blocks="course", blur_px=blur)
        super().__init__("prompt", config, **kwargs)

    def _build_cubes(self):
        self.goals = XY[list(SLOTS)]
        super()._build_cubes()

    def _reset_cubes(self, options):
        for actor, _ in self.blocks.values():
            self.scene.remove_actor(actor)
        self.blocks.clear()
        self.index = self.streak = 0
        self.prompt = self.words[0]
        # Same positions and visible faces for both mapping conditions.
        order = self.np_random.permutation(list(self.letters))
        standard = {k: BACK[k] for k in self.letters}
        self.hidden = standard
        if self.mapping == "shuffle":
            for _ in range(20000):
                values = self.np_random.permutation(list(standard.values()))
                candidate = dict(zip(self.letters, values, strict=True))
                if candidate != standard and feasible(self.words, candidate):
                    self.hidden = candidate
                    break
            else:
                raise RuntimeError("No feasible shuffle found")
        if not feasible(self.words, self.hidden):
            raise ValueError("Every expression needs a representable one- or two-digit result")
        self.answers = [calculate("".join(self.hidden[c] for c in w)) for w in self.words]
        # Draw the layout independently so changing the mapping or the
        # occupancy condition never changes the pose noise for a given cube.
        cells = np.array(BANK)
        displaced = self.layout_rng.choice(BANK, size=len(SLOTS), replace=False)
        if self.layout in ("occupied", "crowded"):
            cells[displaced] = SLOTS
        xy = XY[cells]
        yaw = np.zeros(len(cells))
        if self.layout in ("scatter", "crowded"):
            xy += self.layout_rng.uniform(-.005, .005, xy.shape)
            yaw = self.layout_rng.uniform(-6., 6., len(cells))
        elif self.layout == "pairs":
            # Four adjacent pairs. A centered storage placement restores
            # the original 62 mm pitch after the right member is picked.
            xy[1::2, 1] = xy[::2, 1] + self.layout_rng.uniform(.049, .051, len(cells)//2)
        self.start = {}
        for cell, k, point, angle in zip(cells, order, xy, yaw, strict=True):
            self.start[str(k)] = dict(cell=int(cell), xy=point.tolist(), yaw_deg=float(angle))
            self.blocks[str(k)] = self._block(str(k), point, angle, back=self.hidden[k])

    def reset(self, *, seed=None, options=None):
        self.layout_rng = np.random.default_rng(None if seed is None else [seed, 2718])
        TabletopEnv.reset(self, seed=seed, options=options)
        self.robot.set_qpos(PARK)
        self.robot.set_qvel(np.zeros(6))
        for _ in range(4 * self.config.substeps):
            self.scene.step()
        return self._observation(), {}

    def _correct(self):
        if np.max(abs(self.robot.get_qpos() - PARK)) >= .08:
            return False
        return self._valid_slots(GRIPPER_LINKS)

    def _valid_slots(self, grippers):
        answer = self.answers[self.index]
        contacts = set(self._active_contacts())
        for i, goal in enumerate(self.goals):
            nearby = [(k, a, b) for k, (a, b) in self.blocks.items()
                      if np.max(abs(a.pose.p[:2] - goal)) < .030]
            if i >= len(answer):
                if nearby:
                    return False
                continue
            if len(nearby) != 1:
                return False
            k, actor, body = nearby[0]
            r = actor.pose.to_transformation_matrix()[:3, :3]
            if (self.hidden[k] != answer[i] or r[2, 2] > -np.cos(np.deg2rad(self.config.tilt_limit_deg))
                    or -r[0, 0] < np.cos(np.deg2rad(self.config.yaw_limit_deg))
                    or np.linalg.norm(actor.pose.p[:2] - goal) > self.config.tolerance_m
                    or frozenset((actor.name, "table")) not in contacts
                    or any(frozenset((actor.name, jaw)) in contacts for jaw in grippers)
                    or np.linalg.norm(body.linear_velocity) >= .015
                    or np.linalg.norm(body.angular_velocity) >= .20):
                return False
        return True

    def _diagnostics(self):
        return {}

    @staticmethod
    def _satisfies_task(info):
        # Explicit submission prevents accidental advancement while exploring.
        return False

    def step(self, action):
        obs, reward, done, timeout, info = super().step(action)
        self.streak = self.streak + 1 if self._correct() else 0
        return obs, reward, done, timeout, info

    def submit(self):
        """Submit once. Rejection ends the sequence, preventing answer probing."""
        if self._done:
            raise RuntimeError("Sequence ended")
        accepted = self.streak >= self.config.success_hold_steps
        self.streak = 0
        if accepted:
            self.index += 1
        self._done = not accepted or self.index == len(self.words)
        self.prompt = "" if self._done else self.words[self.index]
        return self.prompt, accepted
