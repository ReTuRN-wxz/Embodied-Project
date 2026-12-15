"""Continuous two-arm arithmetic task with a single drop, clock and sequence."""
from string import ascii_uppercase

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from track1.arm_spec import GRIPPER_LINKS
from track1.spell.paint import BACK
from . import calculate, feasible
from .bench import Bench
from .env import ArithmeticEnv
from .pile import drop

# Three near-edge rows. The last address is available for temporary storage.
BANK = np.array([[x, y] for x in (.162, .209, .256) for y in (.018, .087)]
                + [[.154, .156], [.201, .156], [.248, .156]])
GOALS = np.array([[.304, .018], [.304, .087]])
JAWS = {side + "_" + link for side in ("left", "right") for link in GRIPPER_LINKS}


def edge(env, sideways=False):
    """All 26 fall. Put the working set on the near shoulder of the heap."""
    rng = env.np_random
    initial = {}

    def release(k, xyz, rotation):
        q = rotation.as_quat(scalar_first=True)
        env.add(str(k), xyz, q)
        initial[str(k)] = [*xyz.tolist(), *q.tolist()]

    letters = "HUNTI" if sideways else "HUNTIE"
    cells = (0, 1, 4, 5, 6, 7)
    for k, cell in zip(rng.permutation(list(letters)), cells[:len(letters)], strict=True):
        xy = BANK[cell] + rng.uniform(-.003, .003, 2)
        release(k, np.r_[xy, rng.uniform(.055, .115)],
                Rotation.from_euler("xyz", rng.uniform(-.045, .045, 3)))
    # Two double-decker stacks. Each conceals one of the four answer digits.
    for site, stack in zip(rng.permutation([2, 3]), (rng.permutation(list("XP")), "DF"), strict=True):
        center = BANK[site] + rng.uniform(-.002, .002, 2)
        for layer, k in enumerate(stack):
            xy = center + rng.uniform(-.0008, .0008, 2)
            release(k, np.r_[xy, .05 + .055*layer],
                    Rotation.from_euler("zy", [rng.uniform(-.04, .04), np.pi]))
    if sideways:
        # Controlled visibility trial. Both wrists have a line of sight to
        # the opposite printed faces of E above two supports.
        x = rng.uniform(.200, .205)
        for layer, k in enumerate("SBE"):
            rot = Rotation.from_euler("x", np.pi/2 if k == "E" else 0.)
            release(k, np.array([x+.001*layer, .174, .050+.056*layer]), rot)
    rest = [k for k in ascii_uppercase if k not in initial]
    for i, k in enumerate(rng.permutation(rest)):
        # Quarter turns and small release angles allow sideways and tilted landings.
        x, y = divmod(i % 8, 2)
        pos = np.array([.149+.055*x, .254+.055*y, .061+.064*(i//8)])
        pos[:2] += rng.uniform(-.008, .008, 2)
        rot = Rotation.from_euler("xyz", [*rng.uniform(-.22, .22, 2), rng.uniform(-np.pi, np.pi)])
        release(k, pos, rot * Rotation.from_euler("x", int(rng.integers(4))*np.pi/2))
    return initial


class Session(Bench):
    goals = GOALS
    submit = ArithmeticEnv.submit

    def __init__(self, words, budget=16000, *, digital=False):
        self.words = tuple(words)
        self.digital = digital
        self.hidden = BACK
        if (not self.words or any(not w or not set(w) <= BACK.keys() for w in self.words)
                or (not digital and not feasible(self.words, BACK))):
            raise ValueError("Use feasible uppercase prompts")
        self.answers = [calculate("".join(BACK[k] for k in w)) for w in self.words]
        self.recorder_hook = None
        self.checking = False
        super().__init__(budget=budget)

    def _build_cubes(self):
        super()._build_cubes()
        if self.digital:
            return
        marks = self.scene.create_actor_builder()
        for x, y in GOALS:
            for sign in (-1, 1):
                for dx, dy in ((sign*.021, 0.), (0., sign*.021)):
                    marks.add_box_visual(pose=sapien.Pose([x+dx, y+dy, .0004]),
                                         half_size=[.001 if dx else .022, .001 if dy else .022, .0002],
                                         material=[.55, .25, .66])
        marks.build_static(name="answer_slots")

    def submit_digital(self, expression, answer, memory):
        """Score once. Equal numerical results cannot mask a mistaken mapping."""
        if not self.digital or self._done or not self.prompt:
            raise RuntimeError("No pending digital question")
        accepted = (all(memory.get(k) == self.hidden[k] for k in self.prompt)
                    and expression == "".join(self.hidden[k] for k in self.prompt)
                    and answer == self.answers[self.index])
        if accepted:
            self.index += 1
        self._done = not accepted or self.index == len(self.words)
        self.prompt = "" if self._done else self.words[self.index]
        return self.prompt, accepted

    def start(self, seed, layout):
        self.layout = layout
        self.prompt = self.words[0]
        self.index = self.streak = 0
        self.checking = False
        spawn = {"edge":edge, "side":lambda env: edge(env, sideways=True), "loose":None}
        return drop(self, seed, layout=spawn[layout])

    def step(self, action):
        obs, reward, done, timeout, info = super().step(action)
        if self.checking:
            parked = np.max(abs(obs["state"]["arm"] - self.home_action)) < .08
            valid = parked and ArithmeticEnv._valid_slots(self, JAWS)
            self.streak = self.streak + 1 if valid else 0
        if self.recorder_hook:
            self.recorder_hook(self)
        return obs, reward, done, timeout, info
