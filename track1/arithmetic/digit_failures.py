"""Summarize unresolved letters on the first failed prompt using audit data only."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from track1.spell.paint import BACK
from .review import occluders, verify


def close_probes(episode):
    """Approximate the intended target using the pre-action center within 10 mm.

    A nearby center is no guarantee the gripper actually picked that cube.
    """
    events = episode["events"]
    snapshots = episode["evaluator"]
    for i,frame in enumerate(snapshots):
        start = frame["event"]
        action = events[start]
        if action["action"]!="probe":
            continue
        point = np.r_[np.array(action["xy"])*1000,30*action["level"]-15]
        distance,key = min((np.linalg.norm(point-xyz),k) for k,xyz in frame["xyz_mm"].items())
        if distance>=10:
            continue
        end = snapshots[i+1]["event"] if i+1<len(snapshots) else len(events)
        peeks = [a["observed"] for a in events[start:end] if a["action"]=="peek"]
        yield key,peeks


def analyze(episodes):
    counts = Counter()
    status = Counter()
    targets = Counter()
    unresolved = Counter()
    for e in episodes:
        verify(e,e["words"],40)
        if e["success"]:
            continue
        status[e["status"]] += 1
        question = e["questions"][-1]
        missing = set(question["word"])-question["memory"].keys()
        unresolved[len(missing)] += 1
        probes = list(close_probes(e))
        pos = e["evaluator"][-1]["xyz_mm"]
        for key in missing:
            targets[key] += 1
            x,y,_ = pos[key]
            readings = [marks for k,marks in probes if k==key]
            if any(key in marks for marks in readings):
                category = "letter visible in wrist"
            elif any(readings):
                category = "wrist image, no target letter"
            elif readings:
                category = "no wrist image"
            elif x<97 or x>396 or np.hypot(x,min(abs(y),abs(y-358)))>368:
                category = "unprobed near boundary"
            elif occluders(pos,key):
                category = "unprobed behind another block"
            else:
                category = "other unprobed"
            counts[category] += 1
    print("Failures",dict(status))
    print("Missing letters per failed prompt",dict(unresolved))
    print("Unresolved letters",sum(targets.values()),targets.most_common())
    print("6 or 9",sum(n for key,n in targets.items() if BACK[key] in ("6","9")))
    print("Probe history",dict(counts))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    analyze(json.loads((args.run/"metrics.json").read_text(encoding="utf-8"))["episodes"])
