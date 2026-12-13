"""Train an RGB-only held-object detector from gripper events in Stack demos."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from track1.stack_rgb import cube_features


def features(x):
    # Pixel units, relative to 640x480. A gripped block is anchored to the wrist.
    a, u, v, w, h = np.moveaxis(np.asarray(x)[..., :5], -1, 0)
    return np.stack([a/307200, u/640, v/480, w/640, h/480], axis=-1)


def design(x, center, scale):
    z = (features(x)-center)/scale
    return np.concatenate((np.ones_like(z[..., :1]), z, z**2), axis=-1)


def train(x, y, ids):
    center = np.median(features(x[y]), axis=0)
    scale = np.maximum(np.std(features(x), axis=0), .01)
    phi = design(x, center, scale)
    # Distribute one vote per episode across all its labeled observations.
    w = 1 / np.bincount(ids)[ids]
    w /= w.mean()

    def objective(beta):
        logits = phi@beta
        loss = w @ (np.logaddexp(0, logits)-y*logits)
        grad = phi.T @ (w*(expit(logits)-y))
        return loss + .05*(beta@beta), grad + .1*beta

    fit = minimize(objective, np.zeros(phi.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return dict(center=center.tolist(), scale=scale.tolist(), weights=fit.x.tolist())


def scores(model, x):
    return expit(design(x, model["center"], model["scale"]) @ model["weights"])


def held_score(model, wrist_rgb):
    """Single-frame score for a real wrist camera with the demo mounting."""
    return float(scores(model, cube_features(wrist_rgb)))


def replay(directory):
    stages = json.loads((directory/"stages.json").read_text())
    frames = np.load(directory/"wrist.npy")
    ids, labels, samples = [], [], []
    for r in stages:
        if "close" not in r:
            continue
        for frame in frames[frames[:, 0] == r["episode"]]:
            t = frame[1]
            positive = r["close"]+6 <= t < r["release"]-6
            negative = t < r["close"]-12 or t > r["release"]+12
            if positive or negative:
                ids.append(r["episode"])
                samples.append(frame[2:])
                labels.append(positive)
    x, y, ids = np.asarray(samples), np.asarray(labels), np.asarray(ids)
    test = ids%5 == 4
    model = train(x[~test], y[~test], ids[~test])
    widths = [r["width"] for r in stages if "width" in r and r["split"] == "train"]
    q1, q3 = np.percentile(widths, [25, 75])
    model["native_width"] = [q1-2*(q3-q1), q3+2*(q3-q1)]
    estimates = scores(model, x[test]) >= .5
    actual = y[test]
    result = dict(train_episodes=len(set(ids[~test])), test_episodes=len(set(ids[test])),
                  true_positive=int(sum(estimates & actual)), false_positive=int(sum(estimates & ~actual)),
                  true_negative=int(sum(~estimates & ~actual)), false_negative=int(sum(~estimates & actual)))
    print(result)
    (directory/"grasp_model.json").write_text(json.dumps(dict(model=model, metrics=result), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    replay(parser.parse_args().folder)
