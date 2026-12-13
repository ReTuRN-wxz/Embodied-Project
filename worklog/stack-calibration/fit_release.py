"""Fit a bounded post-release drift estimate with no simulator truth labels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from visual_bias import samples


FIELDS = ("seed", "reach_m", "radial_mm", "transverse_mm")


def measurements(paths):
    for path in paths:
        for row in samples(json.loads(path.read_text())):
            if row[4]:
                yield row[0], float(np.linalg.norm(row[2:4])), float(row[-2]), float(row[-1])


def fit(rows):
    x = np.array(rows, dtype=float)
    if len(rows) < 2 or np.ptp(x[:, 1]) < 1e-6:
        raise ValueError("Need corrected visual observations at different reaches")
    if not np.isfinite(x).all() or len(np.unique(x[:, 0])) != len(x):
        raise ValueError("Invalid observations or overlapping seeds")
    design = np.column_stack([np.ones(len(x)), x[:, 1] - .23])
    beta = least_squares(lambda b: design @ b - x[:, 2], [0., 0.], loss="soft_l1", f_scale=.5).x
    return dict(samples=len(x), intercept_mm=float(beta[0]), slope_mm_per_m=float(beta[1]),
                transverse_mm=float(np.median(x[:, 3])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", type=Path)
    parser.add_argument("--csv", type=Path, help="Read compact calibration measurements")
    parser.add_argument("--export", type=Path, help="Save measurements to a new CSV")
    args = parser.parse_args()
    if bool(args.logs) == bool(args.csv):
        parser.error("Choose either rollout logs or --csv")
    if args.csv:
        with args.csv.open() as file:
            rows = [[r[k] for k in FIELDS] for r in csv.DictReader(file)]
    else:
        rows = list(measurements(args.logs))
    print(json.dumps(fit(rows), indent=2))
    if args.export:
        with args.export.open("x", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows(rows)
