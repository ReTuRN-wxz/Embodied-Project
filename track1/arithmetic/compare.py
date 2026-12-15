"""Match starts and score the first prompt and complete sequence separately."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from .explore_report import score
from track1.spell.paint import BACK

DEADLINE = 16000


def summary(episode):
    q = episode["questions"][0] if episode["questions"] else None
    duration = q["start"]+q["ticks"] if q else episode["ticks"]
    progress = score(episode)
    counts = Counter()
    for event in episode["events"]:
        if event["action"] in {"accepted","failed","rejected"}:
            break
        counts[event["action"]] += 1
    last = episode["questions"][-1].get("memory",{}) if q else {}
    return dict(seed=episode["seed"],method=episode["method"],status=episode["status"],
                ordering=episode.get("ordering","legacy"),
                correct=episode["correct"],sequence=int(episode["success"]),
                solved=progress["solved"],letters=progress["letters"],
                pairs=progress["found"],required=progress["required"],
                at120=progress["first_120s"],wrong=progress["wrong"],
                first_ticks=duration,all_ticks=episode["ticks"],
                capped_ticks=episode["ticks"] if episode["success"] else DEADLINE,
                wrong_end=sum(BACK.get(k)!=v for k,v in last.items()),stored_end=len(last),
                fallen_end=episode.get("fallen_end"),
                views=counts["survey"],inspections=counts["probe"],
                clears=counts["uncover"],misses=counts["miss"],
                sha256=episode["initial_sha256"])


def totals(rows):
    counts = {k:sum(r[k] for r in rows) for k in
              ("correct","sequence","solved","pairs","required","at120","wrong")}
    counts.update(episodes=len(rows))
    for key in ("first_ticks","all_ticks","capped_ticks"):
        counts[key.replace("ticks","s")] = round(mean(r[key] for r in rows)/30,2)
    # Time to success censored at a common deadline. Quitting early carries
    # no advantage. A failed first answer pays the full deadline.
    for deadline in (120,240,360,16000/30):
        secs = [r["first_ticks"]/30 if r["solved"] else float("inf") for r in rows]
        counts[f"by{int(deadline)}"] = sum(t<=deadline for t in secs)
        counts[f"capped{int(deadline)}"] = round(mean(min(deadline,t) for t in secs),2)
    return counts


def paired(base, candidate):
    """Seed-matched difference in sequence success and failure-charged time."""
    left = {r["seed"]:r for r in base}
    right = {r["seed"]:r for r in candidate}
    if not left or left.keys()!=right.keys() or len(left)!=len(base) or len(right)!=len(candidate):
        raise ValueError("Require unique matching starts")
    keys = sorted(left)
    delta = np.array([[right[s]["sequence"]-left[s]["sequence"],
                       (right[s]["capped_ticks"]-left[s]["capped_ticks"])/30] for s in keys])
    wins = int((delta[:,0]>0).sum())
    losses = int((delta[:,0]<0).sum())
    p = binomtest(wins,wins+losses).pvalue if wins+losses else 1.
    rng = np.random.default_rng(728)
    draws = rng.integers(len(keys),size=(10000,len(keys)))
    bounds = np.percentile(delta[draws].mean(axis=1),[2.5,97.5],axis=0)
    return dict(wins=wins,losses=losses,exact_p=float(p),
                success_pp=round(100*delta[:,0].mean().item(),2),
                ci_pp=(100*bounds[:,0]).round(2).tolist(),
                time_s=round(delta[:,1].mean().item(),2),ci_s=bounds[:,1].round(2).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--csv",type=Path)
    args = parser.parse_args()
    all_rows = []
    reference = None
    baseline = None
    for folder in args.runs:
        batch = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        identity = {e["seed"]:(e["layout"],e.get("output","physical"),
                              e["initial_sha256"],e.get("words",batch["words"])) for e in batch["episodes"]}
        if not identity or len(identity)!=len(batch["episodes"]):
            parser.error("Empty or duplicate starts")
        if reference is not None and reference!=identity:
            parser.error("Different scenes, prompts or answer modes")
        reference = identity
        rows = [dict(run=folder.name,probes=batch.get("probes"),**summary(e))
                for e in batch["episodes"]]
        all_rows.extend(rows)
        print(folder.name,totals(rows))
        if baseline is None:
            baseline = rows
        else:
            print("Change vs",baseline[0]["run"],paired(baseline,rows))
    if args.csv:
        with args.csv.open("x",newline="",encoding="utf-8") as out:
            writer = csv.DictWriter(out,fieldnames=list(all_rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(all_rows)


if __name__ == "__main__":
    main()
