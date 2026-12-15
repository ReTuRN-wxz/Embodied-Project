"""Verify matched digit trials and aggregate by number of required letters."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from track1.spell.paint import BACK
from .compare import DEADLINE
from .digit_schedule import BANDS, load
from .review import verify


def row(episode,words,probes):
    audit = verify(episode,words,probes)
    errors,observed = set(),set()
    counts = Counter()
    surveys = 0
    for event in episode["events"]:
        counts[event["action"]] += 1
        if event["action"]=="prompt":
            surveys = 0
        elif event["action"]=="survey":
            surveys += 1
            if surveys>probes+2:
                raise ValueError("Survey budget exceeded")
        for key,value in event.get("memory",{}).items():
            if BACK[key]==value:
                observed.add(key)
            else:
                errors.add(key)
    needed = set("".join(words))
    band = next(b for b,sizes in BANDS.items() if len(needed) in sizes)
    # Count every required pair observed anywhere on this run, including
    # observations the fresh controller later discards.
    answers = episode["correct"]
    first = episode["questions"][0] if answers else None
    return dict(seed=episode["seed"],words=" ".join(words),band=band,
                required=len(needed),found=len(needed&observed),
                wrong="".join(sorted(errors)),blocked=audit["blocked"],
                raised=audit["raised"],side_or_tilt=audit["side_or_tilt"],
                first=int(answers>0),second=int(answers>1),sequence=int(answers==3),
                first_ticks=first["start"]+first["ticks"] if first else DEADLINE,
                all_ticks=episode["ticks"],
                capped_ticks=episode["ticks"] if answers==3 else DEADLINE,
                attempts=audit["attempts"],probes=counts["probe"],moves=counts["uncover"],
                nudges=counts["nudge"],views=counts["survey"],misses=counts["miss"],
                fallen=audit["fallen"],status=episode["status"],sha256=episode["initial_sha256"])


def read_run(path,schedule):
    report = json.loads((path/"metrics.json").read_text(encoding="utf-8"))
    episodes = report["episodes"]
    if [e["seed"] for e in episodes]!=list(schedule) or report["probes"]!=40:
        raise ValueError("Missing, reordered or duplicate seeds, or inconsistent budget")
    methods = {(e["method"],e["ordering"]) for e in episodes}
    if len(methods)!=1:
        raise ValueError("Mixed methods")
    method,order = methods.pop()
    results = []
    for e in episodes:
        words = schedule[e["seed"]]
        if (e["layout"]!="loose" or e["words"]!=words or e["task"]!="digits"
                or e["total"]!=3 or len(e["initial_sha256"])!=64):
            raise ValueError("Wrong scene, words or task")
        if e["method"]=="fresh":
            prompts = [a for a in e["events"] if a["action"]=="prompt"]
            if any(a["known"] for a in prompts):
                raise ValueError("Cross-prompt memory in the fresh control")
        results.append(dict(method=method,ordering=order,**row(e,words,40)))
    return results


def summarize(rows):
    return dict(n=len(rows),first=sum(r["first"] for r in rows),
                second=sum(r["second"] for r in rows),complete=sum(r["sequence"] for r in rows),
                recovery_pct=round(100*sum(r["found"] for r in rows)/sum(r["required"] for r in rows),1),
                mean_attempts=round(mean(r["attempts"] for r in rows),2),
                capped_s=round(mean(r["capped_ticks"] for r in rows)/30,2),
                wrong_runs=sum(bool(r["wrong"]) for r in rows),fallen=sum(r["fallen"] for r in rows))


def paired(rows,other):
    """Resample first-word groups so each draw retains all three bands."""
    groups = {}
    wins = losses = 0
    for a,b in zip(rows,other,strict=True):
        if any(a[k]!=b[k] for k in ("seed","words","sha256","blocked","raised","side_or_tilt")):
            raise ValueError("Mismatched scene or prompt sequence")
        delta = a["sequence"]-b["sequence"]
        wins += delta>0
        losses += delta<0
        group = groups.setdefault(a["words"].split()[0],{})
        if a["band"] in group:
            raise ValueError("Duplicate first-word group")
        group[a["band"]] = [100*delta,(a["capped_ticks"]-b["capped_ticks"])/30]
    diffs = np.array([[group[b] for b in BANDS] for group in groups.values()]).mean(axis=1)
    draws = np.random.default_rng(728).integers(len(diffs),size=(10000,len(diffs)))
    interval = np.percentile(diffs[draws].mean(axis=1),[2.5,97.5],axis=0)
    return dict(wins=wins,losses=losses,delta_pp=round(float(diffs[:,0].mean()),2),
                ci_pp=interval[:,0].round(2).tolist(),delta_s=round(float(diffs[:,1].mean()),2),
                ci_s=interval[:,1].round(2).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule",type=Path)
    parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--csv",type=Path)
    args = parser.parse_args()
    schedule = load(args.schedule)
    rows = []
    reference = None
    for path in args.runs:
        group = read_run(path,schedule)
        if reference is None:
            reference = group
        else:
            print("First run minus",path.name,paired(reference,group))
        print(path.name,summarize(group))
        for band in BANDS:
            print(band,summarize([r for r in group if r["band"]==band]))
        rows.extend(group)
    if args.csv:
        with args.csv.open("x",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
