"""Summarize the matched cost-aware controller and the new flow controller."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

from track1.spell.paint import BACK
from .digit_report import read_run, summarize, paired
from .digit_schedule import load


def events(episodes):
    totals = Counter()
    failures = Counter()
    for e in episodes:
        if not e["success"]:
            failures[e["status"]] += 1
        extras = set()
        checked = False
        recovery = False
        for a in e["events"]:
            kind = a["action"]
            if kind=="direct":
                totals["direct transitions"] += 1
                totals["interpolation ticks bypassed"] += a.get("bypassed_ticks",0)
            elif kind=="probe":
                checked = False
            elif kind=="recheck":
                totals["rechecks"] += 1
                checked = a["observed"] is not None
            elif kind=="learned" and checked:
                letter,symbol = a["glyph"],a["observed"]
                if not letter.isalpha():
                    letter,symbol = symbol,letter
                totals["correct rechecks" if BACK[letter]==symbol else "wrong rechecks"] += 1
                checked = False
            elif kind=="recovery":
                recovery = True
                totals["fallback "+a["kind"]] += 1
                extras.add(a["kind"])
            elif recovery and kind=="accepted":
                extras.add("answer after fallback")
        for label in extras:
            totals["runs with "+label] += 1
        if recovery and e["success"]:
            totals["completions after fallback"] += 1
    print("Failure stops",dict(failures))
    print("Controller events",dict(totals))


def matched(a,b,repeats,schedule):
    """Retain all first attempts. Use paired repeats only for reset mismatches."""
    keys = ("sha256","raised","side_or_tilt","blocked")
    mismatch = {x["seed"] for x,y in zip(a,b,strict=True)
                if any(x[k]!=y[k] for k in keys)}
    saved = [dict(source="first",paired=int(r["seed"] not in mismatch),**r)
             for r in a+b]
    if not mismatch and not repeats:
        return a,b,saved
    print("Original reset mismatch",sorted(mismatch))
    exact = [[r for r in group if r["seed"] not in mismatch] for group in (a,b)]
    for raw,subset in zip((a,b),exact,strict=True):
        print(raw[0]["method"],"raw",summarize(raw),"matching only",summarize(subset))
    if not repeats or not mismatch:
        raise ValueError("Expected paired repeats for precisely the mismatched resets")
    required = {seed:schedule[seed] for seed in schedule if seed in mismatch}
    for raw,path in zip((a,b),repeats,strict=True):
        extra = read_run(path,required)
        if any((r["method"],r["ordering"])!=(raw[0]["method"],raw[0]["ordering"]) for r in extra):
            raise ValueError("Repeat has a different controller")
        saved.extend(dict(source="repeat",paired=1,**r) for r in extra)
        replacement = {r["seed"]:r for r in extra}
        raw[:] = [replacement.get(r["seed"],r) for r in raw]
    return a,b,saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule",type=Path)
    parser.add_argument("original",type=Path)
    parser.add_argument("new",type=Path)
    parser.add_argument("--repeats",nargs=2,type=Path,metavar=("BASE","NEW"))
    parser.add_argument("--csv",type=Path)
    args = parser.parse_args()
    schedule = load(args.schedule)
    a,b = [read_run(path,schedule) for path in (args.original,args.new)]
    a,b,saved = matched(a,b,args.repeats,schedule)
    print("New minus original",paired(b,a))
    for rows in (a,b):
        print(rows[0]["method"],summarize(rows))
        print("Through each deadline",[(s,sum(row["sequence"] and row["all_ticks"]<=s*30
                                               for row in rows)) for s in (240,300,360,420,480)])
        print("Incorrect stored pairs",[(r["seed"],r["wrong"]) for r in rows if r["wrong"]])
    common = [(y["all_ticks"]-x["all_ticks"])/30 for x,y in zip(a,b,strict=True)
              if x["sequence"] and y["sequence"]]
    if common:
        print("Common completions",len(common),"new faster",sum(t<0 for t in common),
              "mean time change (s)",round(mean(common),2))
    combined = {}
    for path in [args.new]+([args.repeats[1]] if args.repeats else []):
        for episode in json.loads((path/"metrics.json").read_text(encoding="utf-8"))["episodes"]:
            combined[episode["seed"]] = episode
    events(combined.values())
    if args.csv:
        with args.csv.open("x",encoding="utf-8",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(saved[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(saved)


if __name__=="__main__":
    main()
