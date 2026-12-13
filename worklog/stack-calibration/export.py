"""Publish small per-seed metrics and checks from the frozen H20 runs."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from summary import load, compare


PAIRS = [
    ("standard", "heldbaseline", "heldnew", 3000, 500),
    ("random15", "random_old", "random_new", 4000, 300),
    ("limit048", "baselineweak", "frozenweak", 6000, 100),
    ("limit032", "baselinelower", "frozenlower", 6000, 100),
]


def describe(rows):
    return dict(total=len(rows), first=sum(r.get("first",False) for r in rows),
                passed=sum(r["final"] for r in rows),
                retries=sum(r["retries"] for r in rows),
                median_mm=median(r["final_mm"] for r in rows),
                over25=sum(r["final_mm"] > 25 for r in rows),
                median_steps=median(r["steps"] for r in rows),
                max_steps=max(r["steps"] for r in rows))


def audit(rows, frozen):
    out = []
    for seed, row in rows.items():
        assert frozen[seed]["final"] == row["final"]
        assert abs(frozen[seed]["final_mm"]-row["final_mm"]) < .001
        phases = {stage["phase"]:stage for stage in row.get("stages", [])}
        if "lift" not in phases:
            continue
        lift = phases["lift"]
        R = Rotation.from_quat(np.roll(lift["rotation"], -1)).as_matrix()
        tilt = np.degrees(np.arccos(np.clip(R[2,2],-1,1)))
        out.append([seed, abs(lift["q"][5]-phases["close"]["q"][5]), float(tilt),
                    int(lift["grasp"] and lift["red"][2] > .035),
                    int(phases.get("carry", {}).get("grasp", False)),
                    int(phases.get("seat", {}).get("contact", False))])
    return out


def main(root, dest):
    rows = []
    stats = {}
    for group, old, new, start, count in PAIRS:
        a, b = (load(root/(k+".json")) for k in (old, new))
        assert a.keys() == b.keys() == set(range(start, start+count))
        assert all(0 <= r["steps"] <= 700 for r in [*a.values(), *b.values()])
        print(group)
        compare(a, b)
        stats[group] = [describe(x.values()) for x in (a,b)]
        for i in sorted(a):
            record = dict(group=group, seed=i)
            for name, r in (("old", a[i]), ("new", b[i])):
                record.update({name+"_first":int(r.get("first",False)), name+"_pass":int(r["final"]),
                               name+"_mm":round(r["final_mm"],4), name+"_steps":r["steps"],
                               name+"_retry":r["retries"], name+"_last":r.get("last","plan")})
            rows.append(record)
        if group == "standard":
            audit_rows = []
            for j, data in enumerate((a,b)):
                measured = load(root/f"audit{j}.json")
                assert set(measured) == set(range(3000,3100))
                audit_rows.extend([[j,*r] for r in audit(measured,data)])
    with (dest/"frozen.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (dest/"grip.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["new","seed","aperture_drift_rad","lift_tilt_deg","lifted","held_after_carry","contact_at_seat"])
        writer.writerows(audit_rows)
    (dest/"frozen.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(__file__).parent)
