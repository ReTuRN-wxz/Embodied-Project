"""Score early search progress without supplying the hidden key to the controller."""
import argparse
import json
from pathlib import Path

from track1.spell.paint import BACK


def score(row):
    # Stop at the first submission or failure, even if later prompts succeed.
    request = row["questions"][0] if row["questions"] else {}
    targets = set(request.get("word", ""))
    memory = request.get("memory", {})
    correct = {k for k, v in memory.items() if BACK.get(k) == v}
    times = {}
    for event in row["events"]:
        for key, value in event.get("memory", {}).items():
            if key in targets and BACK.get(key) == value:
                times.setdefault(key, event["tick"])
        if event["action"] in ("accepted","rejected","failed"):
            break
    return dict(seed=row["seed"], required=len(targets), found=len(targets & correct),
                letters="".join(sorted(targets & correct)), stored=len(memory),
                wrong=len(memory)-len(correct), first_120s=sum(t <= 3600 for t in times.values()),
                solved=int(request.get("success",False)), elapsed_s=row["elapsed_sim_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Matched session output directories")
    args = parser.parse_args()
    reference = None
    for folder in args.runs:
        report = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        episodes = report["episodes"]
        identity = {r["seed"]:(r["layout"],r["initial_sha256"],report["words"],
                               r.get("output","physical")) for r in episodes}
        if not episodes or len(identity)!=len(episodes) or (reference is not None and reference!=identity):
            parser.error("Require unique matched seeds, prompts, layouts and starting RGB digests")
        reference = identity
        rows = [score(r) for r in episodes]
        print(folder.name)
        for r in rows:
            print(r["seed"], r["letters"] or "-", round(r["elapsed_s"],1), "s")
        totals = {k:sum(r[k] for r in rows) for k in
                  ("found","required","stored","wrong","first_120s","solved")}
        totals["mean_sim_s"] = round(sum(r["elapsed_s"] for r in rows)/len(rows),2)
        print(totals)


if __name__ == "__main__":
    main()
