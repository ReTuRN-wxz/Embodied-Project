"""Self-supervised wrist RGB geometry for offline SO-101 Stack replay.

The target is a change in observed joint readings, never a motor command.
The deployed feature extractor uses the same RGB thresholds as stack_demos.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def inputs(obs, stage):
    red, green = obs[:5], obs[5:]
    if red[0] < 5000 or (stage == "seat" and green[0] < 1000):
        return None
    if stage == "pick":
        return red.copy()
    return np.r_[green, green[1:3]-red[1:3], red]


def samples(root, folder, stage):
    from track1.stack_demos import episodes
    features = np.load(folder / "wrist.npy")
    stages = {r["episode"]: r for r in json.loads((folder / "stages.json").read_text())}
    for episode, _, q, _ in episodes(root):
        row = stages[episode]
        if "close" not in row:
            continue
        event = row["close"] if stage == "pick" else row["release"]
        target = np.median(q[event-2:event+1, :5], axis=0)
        for frame in features[features[:, 0] == episode]:
            t = int(frame[1])
            # Fixed windows generate labels only. Neither time nor future state
            # is available to the predictor.
            if t < 6 or not 3 <= event-t <= 24:
                continue
            x = inputs(frame[2:], stage)
            if x is not None:
                yield episode, t, x, target-q[t, :5], event-t, motion(q[t-6:t+1])


def motion(q):
    # End at the observation time. Previous commands are not required.
    return np.r_[q[-1, :5], q[-1, :5]-q[-4, :5], q[-4, :5]-q[-7, :5]]


def fit(x, y, penalty=12):
    center = np.mean(x, axis=0)
    scale = np.maximum(np.std(x, axis=0), 1e-6)
    z = (x-center)/scale
    # Smooth absolute deviation limits the influence of atypical trajectories.
    z = np.column_stack([np.ones(len(z)), z])
    reg = penalty * np.eye(z.shape[1])
    reg[0, 0] = 0
    beta = np.zeros((z.shape[1], y.shape[1]))
    for j in range(y.shape[1]):
        for _ in range(12):
            diff = y[:, j] - z @ beta[:, j]
            w = 1 / np.sqrt(diff**2 + .15**2)
            beta[:, j] = np.linalg.solve(z.T @ (z*w[:, None]) + reg, z.T @ (w*y[:, j]))
    offset, weight = beta[0], beta[1:]
    return {key: value.tolist() for key, value in
            dict(center=center, scale=scale, weight=weight, offset=offset).items()}


def predict(model, x):
    z = (x - np.array(model["center"])) / model["scale"]
    return z @ model["weight"] + model["offset"]


def evaluate(root, folder, stage):
    rows = list(samples(root, folder, stage))
    ids, frames, x, y, distance, q = map(np.array, zip(*rows))
    test = ids%5 == 4
    train = ~test
    average = np.median(y[train], axis=0)
    models = {}
    predictions = {}
    for name, features in (("wrist", x), ("motion", q), ("combined", np.c_[x,q])):
        models[name] = fit(features[train], y[train])
        predictions[name] = predict(models[name], features[test])
    # Choose per-joint predictors with out-of-fold evidence from training only.
    oof = np.zeros((len(ids), len(predictions)+1, 5))
    choices = ["stationary", *predictions]
    for fold in range(4):
        valid = train & ((ids//5)%4 == fold)
        learn = train & ~valid
        for j, features in enumerate((x, q, np.c_[x,q]), start=1):
            oof[valid, j] = predict(fit(features[learn], y[learn]), features[valid])
    losses = np.abs(oof-y[:,None,:])
    errors = np.mean([losses[ids==i].mean(axis=0) for i in sorted(set(ids[train]))], axis=0)
    models["selected"] = [choices[j] for j in errors.argmin(axis=0)]
    predictions["selected"] = np.column_stack([
        np.zeros(test.sum()) if name == "stationary" else predictions[name][:, j]
        for j, name in enumerate(models["selected"])
    ])
    print(stage, models["selected"])
    y = y[test]
    metrics = dict(train_episodes=len(set(ids[train])), test_episodes=len(set(ids[test])),
                   train_frames=int(sum(train)), test_frames=int(sum(test)))
    for key, estimate in (("stationary", 0), ("average", average), *predictions.items()):
        errors = abs(y-estimate)
        per_episode = np.array([errors[ids[test] == i].mean(axis=0) for i in sorted(set(ids[test]))])
        metrics[key] = dict(mae=float(per_episode.mean()), by_joint=per_episode.mean(axis=0).tolist())
    print(stage, {k: round(v["mae"],4) for k,v in metrics.items() if isinstance(v,dict)})
    return models, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    profiles = {stage: evaluate(args.root, args.folder, stage) for stage in ("pick", "seat")}
    (args.folder/"wrist_model.json").write_text(json.dumps(profiles, indent=2))


if __name__ == "__main__":
    main()
