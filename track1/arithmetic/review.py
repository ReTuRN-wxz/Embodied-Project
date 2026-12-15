"""Offline evidence checks for digital sessions with --audit. Never import in a policy."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from track1.spell.paint import BACK
from . import calculate
from .bench import FRONT


def occluders(positions,key):
    """Other cubes whose inner sphere intercepts the ray to the target center.

    Coordinates are rounded millimeters from the evaluator. Use a 13 mm
    sphere inside a 30 mm cube to leave a margin for coordinate rounding.
    This tests one viewing ray. Letters may still be visible from the side.
    """
    eye = 1000*FRONT
    ray = np.asarray(positions[key])-eye
    hits = []
    for other,xyz in positions.items():
        if other==key:
            continue
        offset = np.array(xyz)-eye
        t = (ray@offset)/(ray@ray)
        if 0<t<1 and np.linalg.norm(offset-t*ray)<=13:
            hits.append(other)
    return sorted(hits)


def verify(episode,words,probes):
    """Check that accepted answers follow stored observations on one clock."""
    if episode["output"]!="digital" or not episode["evaluator"]:
        raise ValueError("Expected an audited digital session")
    history = {}
    count = 0
    elapsed = 0
    solved = None
    attempts = 0
    active = None
    by_hand = set()
    observed = set()
    contacts = 0
    for event in episode["events"]:
        action = event["action"]
        if not elapsed<=event["tick"]<=episode["ticks"]<=16000:
            raise ValueError("Nonmonotone or over-budget trace")
        elapsed = event["tick"]
        if action=="forget":
            if episode["method"]!="fresh" or not count:
                raise ValueError("Unexpected memory reset")
            history = {}
        elif action=="prompt":
            if event["word"]!=words[count] or event["known"]!=history:
                raise ValueError("Unexpected prompt or memory discontinuity")
            active = words[count]
            attempts = 0
        elif action in ("nudge","uncover","probe"):
            attempts += 1
            contacts += 1
            if attempts>probes:
                raise ValueError("Manipulation budget exceeded")
        elif action in ("survey","learned"):
            current = event["memory"]
            if not history.items()<=current.items():
                raise ValueError("Changed a previously recorded mapping")
            new = current.keys()-history.keys()
            observed.update(new)
            if action=="learned":
                a,b = event["glyph"],event["observed"]
                k,symbol = (a,b) if a.isalpha() else (b,a)
                if current.get(k)!=symbol or new-{k}:
                    raise ValueError("Unexpected in-hand association")
                by_hand.update(new)
            history = current
        elif action=="solve":
            expression = "".join(history[k] for k in active)
            solved = expression,expression if episode.get("task")=="digits" else calculate(expression)
            if solved!=(event["expression"],event["answer"]):
                raise ValueError("Solve does not follow observation history")
        elif action=="accepted":
            question = episode["questions"][count]
            if (not solved or solved!=(question["expression"],question["answer"])
                    or solved[1]!=event["answer"] or history!=question["memory"]
                    or not question["success"] or question["word"]!=active
                    or any(history[k]!=BACK[k] for k in active)):
                raise ValueError("Incorrect acceptance")
            solved = None
            count += 1
    if count!=episode["correct"] or episode["success"]!=(count==len(words)):
        raise ValueError("Completion count is inconsistent")
    first = episode["evaluator"][0]
    if episode["events"][first["event"]]["action"] not in ("probe","uncover","nudge"):
        raise ValueError("Missing pre-manipulation snapshot")
    pos = first["xyz_mm"]
    required = "".join(dict.fromkeys("".join(words)))
    blocked = "".join(k for k in required if occluders(pos,k))
    return dict(seed=episode["seed"],success=int(episode["success"]),accepted=count,
                ticks=episode["ticks"],raised=episode["raised"],side_or_tilt=episode["side_or_tilt"],
                blocked=blocked,required_letters=required,distinct_pairs=len(observed),
                from_grasp=len(by_hand),attempts=contacts,fallen=episode["fallen_end"],
                wrong="".join(k for k,v in history.items() if BACK[k]!=v))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--csv",type=Path)
    args = parser.parse_args()
    batch = json.loads((args.directory/"metrics.json").read_text(encoding="utf-8"))
    rows = [verify(e,e.get("words",batch["words"]),batch["probes"]) for e in batch["episodes"]]
    if not rows or len({r["seed"] for r in rows})!=len(rows):
        raise ValueError("Require a nonempty set of unique seeds")
    print("Accepted prompt counts",dict(Counter(r["accepted"] for r in rows)))
    print("Blocked center count and completion",dict(Counter(
        (len(r["blocked"]),r["success"]) for r in rows)))
    print("Stored",sum(r["distinct_pairs"] for r in rows),"wrong",sum(len(r["wrong"]) for r in rows),
          "fallen",sum(r["fallen"] for r in rows))
    if args.csv:
        with args.csv.open("x",encoding="utf-8",newline="") as out:
            writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
