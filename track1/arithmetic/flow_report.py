"""Summarize the matched cost-aware controller and the new flow controller."""
import argparse
from collections import Counter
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule",type=Path)
    parser.add_argument("original",type=Path)
    parser.add_argument("new",type=Path)
    args = parser.parse_args()
    schedule = load(args.schedule)
    a,b = [read_run(path,schedule) for path in (args.original,args.new)]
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
    events(json.loads((args.new/"metrics.json").read_text(encoding="utf-8"))["episodes"])


if __name__=="__main__":
    main()
