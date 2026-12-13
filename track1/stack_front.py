"""Estimate a coarse joint-space reference from initial real Stack RGB frames.

Use only the native observation coordinates for replay. This module does not
convert to radians, solve a control trajectory or emit actuator commands.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from track1.stack_rgb import cube_features
from track1.stack_wrist import fit, predict


def basis(blobs):
    # Quadratic image-plane basis approximates local distortion and foreshortening.
    u, v = ((blobs[..., 1:3] - [110, 220]) / 80).T
    return np.stack((u, v, u*v, u*u, v*v), axis=-1)


def estimate(profile, images):
    if len(images) < 4:
        raise ValueError("Expected at least four initial RGB observations")
    masks = np.stack([cube_features(image) for image in images])
    estimates = {}
    for stage, blob in (("pick", masks[:, :5]), ("seat", masks[:, 5:])):
        model = profile[stage]["model"]
        obs = np.median(blob, axis=0)
        if (np.any(obs < model["minimum"]) or np.any(obs > model["maximum"])
                or np.max(np.ptp(blob[:, 1:3], axis=0)) > 5):
            estimates[stage] = None
        else:
            estimates[stage] = predict(model, basis(obs)).tolist()
    return estimates


def calibrate(root, folder):
    from track1.stack_demos import episodes
    features = np.load(folder/"front.npy")
    stages = {r["episode"]: r for r in json.loads((folder/"stages.json").read_text())}
    data = list(episodes(root))
    profiles = {}
    for stage, key, columns in (("pick", "close", slice(2, 7)), ("seat", "release", slice(7, 12))):
        rows = []
        for i, _, q, _ in data:
            if key not in stages[i]:
                continue
            t = stages[i][key]
            obs = features[(features[:, 0] == i) & (features[:, 1] < 12), columns]
            # Wrist roll cannot be reliably inferred from a colored centroid.
            rows.append((i, np.median(obs, axis=0), np.median(q[t-2:t+1, :4], axis=0)))
        ids, blobs, y = map(np.array, zip(*rows))
        train = ids%5 != 4
        model = fit(basis(blobs[train]), y[train], penalty=.5)
        margin = np.array([200, 8, 8, 6, 6])
        model.update(minimum=(blobs[train].min(axis=0)-margin).tolist(),
                     maximum=(blobs[train].max(axis=0)+margin).tolist())
        error = abs(predict(model, basis(blobs[~train]))-y[~train])
        baseline = abs(y[~train]-np.median(y[train], axis=0))
        metrics = dict(episodes=int(sum(~train)), median_baseline_mae=baseline.mean(axis=0).tolist(),
                       mae=error.mean(axis=0).tolist(), p90=np.percentile(error,90,axis=0).tolist())
        print(stage, "mean absolute native error", baseline.mean(axis=0).round(2), error.mean(axis=0).round(2))
        profiles[stage] = dict(model=model, metrics=metrics)
    (folder/"front_model.json").write_text(json.dumps(profiles, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    calibrate(args.root, args.folder)
