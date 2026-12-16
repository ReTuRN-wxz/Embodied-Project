"""Proposed offline judge. Coordinates are millimetres in the right base frame."""
from dataclasses import dataclass
from math import dist, isfinite
from random import Random

MID = 179
PAD = (205, MID)
LIMIT = 1050  # proposed 35 s at 30 Hz


@dataclass(frozen=True)
class Case:
    source: str
    color: str
    target: tuple
    distractor: tuple

    @property
    def goal(self):
        x, y = self.target
        return x, 2 * MID - y

    @property
    def receiver(self):
        return "right" if self.source == "left" else "left"


def scenario(seed):
    """Balance four commands. Independently shuffle near/far color assignment."""
    r = Random(seed)
    side = ("left", "right")[seed % 2]
    color = ("red", "green")[(seed // 2) % 2]
    base = 2 * MID if side == "left" else 0
    sign = r.choice((-1, 1))
    a = (r.randint(190, 245), base + sign * r.randint(35, 48))
    b = (r.randint(190, 245), base - sign * r.randint(35, 48))
    return Case(side, color, a, b)


@dataclass(frozen=True)
class Frame:
    target: tuple
    distractor: tuple
    holder: str | None = None  # arm with verified grasp and lift
    parked: tuple = ("left", "right")
    settled: bool = True  # target released, stationary, upright on table
    collision: bool = False
    distractor_contact: bool = False


def score(case, frames):
    """Input one consecutive sample per tick, including reset. Evaluator only."""
    stage = "start"
    hold = 0
    tick = -1
    for tick, f in enumerate(frames):
        if tick >= LIMIT:
            return "timeout"
        if any(len(p) != 2 or not all(map(isfinite, p)) for p in (f.target, f.distractor)):
            return "invalid"
        if f.collision or f.distractor_contact or dist(f.distractor, case.distractor) > 5:
            return "interference"
        if tick == 0:
            if f.holder or not f.settled or dist(f.target, case.target) > 1:
                return "reset"
            stage = "pickup"
            continue
        if f.holder is not None and (f.holder in f.parked or f.settled):
            return "invalid"
        if case.source not in f.parked and case.receiver not in f.parked:
            return "overlap"
        if stage in ("pickup", "carry"):
            if case.receiver not in f.parked:
                return "early_receiver"
            if f.holder == case.source:
                stage = "carry"
            elif f.holder is not None:
                return "wrong_arm"
            elif stage == "carry":
                stage = "stage"
        if stage == "stage":
            if f.holder or case.receiver not in f.parked:
                return "early_receiver"
            hold = hold + 1 if (f.settled and case.source in f.parked and dist(f.target, PAD) <= 15) else 0
            if hold >= 6:
                stage, hold = "receive", 0
        elif stage in ("receive", "deliver", "finish"):
            if case.source not in f.parked:
                return "source_return"
            if f.holder == case.receiver and stage != "finish":
                stage = "deliver"
            elif f.holder is not None:
                return "wrong_arm"
            elif stage == "receive" and dist(f.target, PAD) > 15:
                return "lost_stage"
            elif stage in ("deliver", "finish"):
                stage = "finish"
                hold = hold + 1 if (f.settled and case.receiver in f.parked and dist(f.target, case.goal) <= 12) else 0
                if hold >= 30:
                    return "success"
    return "timeout" if tick + 1 >= LIMIT else "incomplete"
