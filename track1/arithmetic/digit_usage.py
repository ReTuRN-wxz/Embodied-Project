"""Offline attribution of first accepted pair observations and repeated probes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .digit_failures import close_probes
from .review import verify


def sources(episode):
    history = {}
    kinds = {}
    for event in episode["events"]:
        action = event["action"]
        if action=="probe":
            glyph = event["glyph"]
            peeks = 0
        elif action=="peek":
            peeks += 1
        elif action in ("survey","learned"):
            if action=="survey":
                kind = "survey"
            elif peeks==2:
                kind = "two in hand"
            elif peeks==1:
                kind = "side plus wrist" if glyph=="?" else "front plus wrist"
            else:
                raise ValueError("Learned without a wrist image")
            current = event["memory"]
            for key in current.keys()-history.keys():
                kinds[key] = kind
            history = current
    return kinds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    episodes = json.loads((args.run/"metrics.json").read_text(encoding="utf-8"))["episodes"]
    counts = Counter()
    required = Counter()
    usage = Counter()
    repeats = Counter()
    for e in episodes:
        if e["method"]=="fresh":
            raise ValueError("Use a policy with continuous memory")
        audit = verify(e,e["words"],40)
        if audit["wrong"]:
            raise ValueError("Attribution assumes correct accepted pairs")
        kinds = sources(e)
        needed = set(audit["required_letters"])
        counts.update(kinds.values())
        required.update(kinds[k] for k in needed & kinds.keys())
        if e["success"]:
            usage["successful"] += 1
            usage["two in hand"] += any(kinds[k]=="two in hand" for k in needed)
            usage["any held read"] += any(kinds[k]!="survey" for k in needed)
        probes = Counter(k for k,_ in close_probes(e))
        result = "complete" if e["success"] else "incomplete"
        repeats[result,"trials with 4+ attempts on one block"] += any(n>=4 for n in probes.values())
        repeats[result,"attempts beyond third"] += sum(max(0,n-3) for n in probes.values())
    print("All first reads",dict(counts))
    print("Required first reads",dict(required))
    print("Successful trials",dict(usage))
    print("Estimated repeats",dict(repeats))


if __name__=="__main__":
    main()
