"""Check paired resets, recompute both center errors and export one row per pair."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(directories):
    rows, expected = {}, {}
    for directory in directories:
        cfg = json.loads((directory/"settings.json").read_text())
        for condition, stress in cfg["suite"].items():
            for seed in range(cfg["start"], cfg["start"] + cfg["count"]):
                key = (condition, seed)
                if expected.setdefault(key, stress) != stress:
                    raise ValueError(f"Conflicting settings {key}")
                path = directory/f"{condition}-{seed}.json"
                if not path.exists():
                    continue
                row = json.loads(path.read_text())
                if (key in rows or (row["condition"], row["seed"]) != key
                        or row["version"] != cfg["version"]):
                    raise ValueError(f"Wrong or duplicate trial {key}")
                errors = [1000*np.linalg.norm(np.array(row["final_m"][c][:2])-row["initial_m"][d])
                          for c, d in (("red", "green"), ("green", "red"))]
                if not np.allclose(errors, [row["error_mm"][c] for c in ("red","green")], atol=.00051):
                    raise ValueError(f"Center mismatch {key}")
                if row["success"] and (row["arm_contact"] or not row["parked"] or max(errors) > 10):
                    raise ValueError(f"Inconsistent score {key}")
                rows[key] = (row, stress)
    if expected.keys() != rows.keys():
        raise ValueError(f"Missing trials {expected.keys()-rows.keys()}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--v1", "--v2"):
        parser.add_argument(flag, nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    old, new = read(args.v1), read(args.v2)
    if not old or old.keys() != new.keys():
        raise ValueError("Mismatched paired attempts")
    rows = []
    for key in sorted(old):
        a, spec = old[key]
        b, spec2 = new[key]
        if (spec != spec2 or a["version"] != "v1" or b["version"] != "v2"
                or a["yaw_deg"] != b["yaw_deg"] or any(
                    not np.allclose(a["initial_m"][c], b["initial_m"][c], rtol=0, atol=1e-6)
                    for c in ("red","green"))):
            raise ValueError(f"Unequal starts or settings {key}")
        record = dict(condition=key[0], seed=key[1])
        for version, trial in (("v1",a), ("v2",b)):
            values = dict(status=trial["status"], steps=trial["steps"],
                          contact=int(trial["arm_contact"]), transfers=len(trial["transfers"]),
                          red_mm=trial["error_mm"]["red"], green_mm=trial["error_mm"]["green"])
            record.update({f"{version}_{name}":v for name,v in values.items()})
        rows.append(record)
    with args.out.open("x",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for label, data in (("v1",old),("v2",new)):
        for name in sorted({k[0] for k in data})+["all"]:
            group = [row for (kind,_),(row,_) in data.items() if kind == name or name == "all"]
            wins = [r["steps"] for r in group if r["success"]]
            print(label,name,len(group),len(wins),sum(t<=360 for t in wins),sum(t<=1350 for t in wins),
                  sum(r["arm_contact"] for r in group),round(np.mean(wins)/30,2) if wins else "-",
                  max(wins,default=0))


if __name__ == "__main__":
    main()
