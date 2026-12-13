"""Compare fully completed rollouts, matching by seed."""
import argparse
import json
from pathlib import Path
from statistics import median
from math import comb


def load(path):
    rows = json.loads(path.read_text())
    result = {r["seed"]: r for r in rows}
    if not rows or len(rows) != len(result):
        raise ValueError(path)
    return result


def compare(base, trial):
    if not trial.keys() <= base.keys():
        raise ValueError("Missing baseline seeds")
    a, b = ([dataset[i] for i in sorted(trial)] for dataset in (base, trial))
    for name, rows in (("base", a), ("trial", b)):
        counts = [sum(r.get(k, 0) for r in rows) for k in ["first", "final", "retries"]]
        print(name, len(rows), counts, "mm", round(median(r["final_mm"] for r in rows), 3),
              "over 25 mm", sum(r['final_mm']>25 for r in rows), "max steps", max(r['steps'] for r in rows))
    gain = [x['seed'] for x,y in zip(a,b) if not x["final"] and y["final"]]
    loss = [x['seed'] for x,y in zip(a,b) if x["final"] and not y["final"]]
    n = len(gain)+len(loss)
    p = min(1., 2*sum(comb(n,i) for i in range(min(len(gain),len(loss))+1))/2**n)
    print("gain", len(gain), gain[:15], "loss", len(loss), loss[:15], "paired exact p", f"{p:.5g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("trials", nargs="+", type=Path)
    args = parser.parse_args()
    baseline = load(args.base)
    for path in args.trials:
        print(path)
        compare(baseline, load(path))
