"""Recheck a frozen digital controller under the previous one-factor stress cases."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import traceback

from track1.arithmetic.session import run
from track1.arithmetic.compare import summary
from .arithmetic_transfer import Stress, CASES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference",type=Path,help="Frozen access run")
    parser.add_argument("out",type=Path,help="CSV. Rerunning resumes after its last completed trial.")
    parser.add_argument("--cases",choices=CASES,nargs="+",
                        default=["grip16","lens","rectified","blur","friction","latency","dark","joint"])
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(1000,1005)))
    args = parser.parse_args()
    batch = json.loads((args.reference/"metrics.json").read_text(encoding="utf-8"))
    ref = {e["seed"]:e for e in batch["episodes"]}
    if not all(ref[s]["layout"]=="loose" and ref[s]["method"]=="access"
               and ref[s]["ordering"]=="cost" and ref[s]["output"]=="digital" for s in args.seeds):
        raise ValueError("Requires a digital free-drop access reference")
    cases = list(dict.fromkeys(["nominal",*args.cases]))
    seeds = list(dict.fromkeys(args.seeds))
    done = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8",newline="") as f:
            for row in csv.DictReader(f):
                seed = int(row["seed"])
                if row["sha256"]!=ref[seed]["initial_sha256"] or (row["case"],seed) in done:
                    raise ValueError("Mismatched reference or duplicate measurement")
                done.add((row["case"],seed))
    with args.out.open("a",encoding="utf-8",newline="") as f:
        for case in cases:
            for seed in seeds:
                if (case,seed) in done:
                    continue
                if case=="nominal":
                    episode = ref[seed]
                else:
                    env = Stress(case,words=batch["words"],digital=True)
                    try:
                        episode = run(env,seed,"loose","access",probes=batch["probes"])
                    finally:
                        env.close()
                result = summary(episode)
                if result["sha256"]!=ref[seed]["initial_sha256"]:
                    raise ValueError("Initial image changed")
                record = dict(case=case,**result)
                writer = csv.DictWriter(f,fieldnames=list(record),lineterminator="\n")
                if not f.tell():
                    writer.writeheader()
                writer.writerow(record)
                f.flush()
                print(case,seed,result["correct"],result["status"],flush=True)


if __name__=="__main__":
    try:
        main()
    except RuntimeError as error:
        if "ErrorDeviceLost" not in str(error):
            raise
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
