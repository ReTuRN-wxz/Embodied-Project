"""Learn on visual outcomes only. Report agreement with independent scores separately."""
import argparse
import json
from pathlib import Path

import numpy as np


def samples(rows):
    for row in rows:
        v = row.get("verdict", {})
        if "alignment" not in v or abs(v["height_mm"]-30)>2 or v["tilt_deg"]>=8:
            continue
        a = v["alignment"]
        goal = np.asarray(a["goal"])
        axis = goal/np.linalg.norm(goal)
        basis = np.array([axis, [-axis[1],axis[0]]])
        correction = np.array(a["offset"])
        # Legacy development traces used a 3 mm gate.
        applied = a.get("applied", 3 < np.linalg.norm(correction) <= 12)
        residual = basis @ v["delta_mm"]
        inclination = basis @ np.array(a["rot"])[:2, 2]
        yield [row["seed"], a["aperture"], *goal, applied, *inclination,
               *(basis @ correction), *residual]


def summarize(rows):
    x = np.array(list(samples(rows)))
    for name, mask in (
        ("all", x[:, 0] >= 0), ("corrected", x[:,4] == 1), ("uncorrected", x[:,4] == 0),
        ("narrow", x[:,1] < .27), ("wide", x[:,1] >= .27),
        ("corrected+narrow", (x[:,4] == 1) & (x[:,1] < .27)),
        ("corrected+wide", (x[:,4] == 1) & (x[:,1] >= .27)),
    ):
        if not mask.any():
            continue
        residual = x[mask,-2:]
        print(name, len(residual), "bias", np.median(residual,axis=0).round(2),
              "p25-75", np.percentile(residual,[25,75],axis=0).round(2).tolist(),
              "miss", sum(np.linalg.norm(residual,axis=1)>4))
    # Screen one-dimensional predictors with robust rank correlations.
    from scipy.stats import spearmanr
    print("rank correlations", np.round(spearmanr(x[:,1:]).statistic[:-2,-2:].T, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    summarize(json.loads(args.log.read_text()))
