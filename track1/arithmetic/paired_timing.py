"""Audit paired runs split into worker batches. Input directories contain metrics.json."""
import argparse
import csv
import json
from collections import Counter
from math import comb
from pathlib import Path
from statistics import mean

from .digit_report import row
from .digit_schedule import load


def compare(schedule, batches, methods):
    if len(set(methods)) != 2 or not schedule:
        raise ValueError("Expected two distinct methods and a nonempty schedule")
    trials = {}
    for batch in batches:
        report = json.loads((batch/"metrics.json").read_text(encoding="utf-8"))
        if report["probes"] != 40:
            raise ValueError("Expected 40 manipulation limit")
        for trial in report["episodes"]:
            method, seed = trial["method"], trial["seed"]
            key = method, seed
            if method not in methods or seed not in schedule or key in trials:
                raise ValueError(f"Unexpected or duplicated {key}")
            if (trial["ordering"], trial["layout"], trial["task"]) != ("cost", "loose", "digits"):
                raise ValueError(f"Inconsistent settings for {key}")
            if trial["total"] != 3 or len(trial["initial_sha256"]) != 64:
                raise ValueError(f"Invalid prompt count or scene hash for {key}")
            if list(schedule[seed]) != trial["words"]:
                raise ValueError(f"Prompt mismatch {key}")
            trials[key] = dict(method=method, **row(trial, schedule[seed], 40))
    missing = {(method, seed) for method in methods for seed in schedule} - trials.keys()
    if missing:
        raise ValueError(f"Missing trials: {sorted(missing)}")
    output = []
    for seed in schedule:
        a, b = (trials[method,seed] for method in methods)
        for field in ("sha256", "blocked", "raised", "side_or_tilt"):
            if a[field] != b[field]:
                raise ValueError(f"Unpaired scene {seed}: {field}")
        output.extend((a,b))
    return output


def stats(rows):
    for group in (rows[::2],rows[1::2]):
        print(group[0]["method"], len(group),
              [sum(r[k] for r in group) for k in ("first","second","sequence")],
              "capped seconds", round(mean(r["capped_ticks"] for r in group)/30,2),
              Counter(r["status"] for r in group))
    delta = Counter(b["sequence"]-a["sequence"] for a,b in zip(rows[::2], rows[1::2], strict=True))
    n = delta[1]+delta[-1]
    p = min(1.,2*sum(comb(n,i) for i in range(min(delta[1],delta[-1])+1))/2**n)
    print("gains",delta[1],"losses",delta[-1],"paired sign p",round(p,4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("batches", type=Path, nargs="+")
    parser.add_argument("--methods", nargs=2, default=["flow","swift"])
    args = parser.parse_args()
    results = compare(load(args.schedule), args.batches, args.methods)
    stats(results)
    with args.output.open("x",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
