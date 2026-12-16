"""Test the proposed scorer with synthetic traces and screen pickup IK only."""
from dataclasses import replace
from math import dist

import numpy as np
from track1.arm_spec import COURSE_URDF
from track1.real_front import profile
from track1.relay.rules import Frame, LIMIT, MID, PAD, scenario, score
from track1.scripted_sort import plan_sort_pickup
from track1.swap_v2 import LocalMotion


def check(c):
    start = Frame(c.target, c.distractor)
    pick = replace(start, holder=c.source, parked=(c.receiver,), settled=False)
    pad = replace(start, target=PAD)
    take = replace(pad, holder=c.receiver, parked=(c.source,), settled=False)
    end = replace(start, target=c.goal)
    trace = [start, pick] + [pad]*6 + [take] + [end]*30
    assert dist(c.target, c.distractor) >= 70
    assert score(c, []) == "incomplete"
    assert score(c, trace) == "success"
    assert score(c, trace[:-1]) != "success"
    assert score(c, [start, pick, take] + [end]*30) != "success"
    assert score(c, [start, pick] + [pad]*5 + [take] + [end]*30) != "success"
    assert score(c, [start]*LIMIT + trace) == "timeout"
    for bad in (replace(pick, collision=True), replace(pick, parked=()),
                replace(pick, distractor_contact=True), replace(pick, distractor=(0, 0))):
        assert score(c, [start, bad]+trace[2:]) != "success"
    assert score(c, trace[:9]+[replace(end, target=(c.goal[0]+13, c.goal[1]))]*30) != "success"


def main():
    cfg = dict(front_K=profile("stack")["rectified_K"], front_from_base=profile("stack")["front_from_base"],
               wrist_K=[[515., 0., 320.], [0., 515., 240.], [0., 0., 1.]])
    arms = {side: LocalMotion(COURSE_URDF, side, sl, cfg, np.full(6,-3.), np.full(6,3.))
            for side, sl in (("left",slice(0,6)), ("right",slice(6,12)))}
    counts = [0, 0]
    for seed in range(100):
        case = scenario(seed)
        check(case)
        for i, (side, p) in enumerate(((case.source, case.target), (case.receiver, PAD))):
            local = (np.array(p) - [0, 2*MID if side == "left" else 0]) / 1000
            counts[i] += bool(plan_sort_pickup(arms[side], local, height=.028, tilt_deg=0.))
    print("100 synthetic scoring cases passed. Pickup IK only, source and pad:", counts)


if __name__ == "__main__":
    main()
