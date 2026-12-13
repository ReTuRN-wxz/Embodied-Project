"""Read-only observer for calibrated SO-101 Stack demonstration replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from track1.stack_grasp import scores
from track1.stack_rgb import cube_features
from track1.stack_wrist import inputs, motion, predict


class StackObserver:
    """Observe 30 Hz native joint state and RGB wrist frames. No actuation."""

    def __init__(self, folder):
        self.detector = json.loads((folder/"grasp_model.json").read_text())["model"]
        self.profiles = json.loads((folder/"wrist_model.json").read_text())
        self.reset()

    def reset(self):
        self.history = []
        self.present = False
        self.votes = []

    def update(self, q, wrist=None):
        features = None if wrist is None else cube_features(wrist)
        return self.observe_features(q, features)

    def observe_features(self, q, features):
        state = np.asarray(q, dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Expected six finite native SO-101 state readings")
        self.history = [*self.history[-6:], state.copy()]
        if features is None:
            return None
        confidence = float(scores(self.detector, features))
        lo, hi = self.detector["native_width"]
        compatible = lo <= state[5] <= hi
        self.votes = [*self.votes[-2:], confidence if compatible else 0.]
        # Require two of the last three camera observations to agree.
        if sum(s >= .5 for s in self.votes) >= 2:
            self.present = True
        elif sum(s < .5 for s in self.votes) >= 2:
            self.present = False
        result = dict(held=self.present, score=confidence)
        if len(self.history) < 7:
            return result
        stage = "seat" if self.present else "pick"
        x = inputs(features, stage)
        if x is None:
            return result
        q_features = motion(np.array(self.history))
        models, _ = self.profiles[stage]
        data = dict(combined=np.r_[x, q_features], motion=q_features, wrist=x)
        residual = np.zeros(5)
        for name in set(models["selected"])-{"stationary"}:
            model = models[name]
            features = data[name]
            if np.max(abs((features-np.array(model["center"]))/model["scale"])) > 5:
                return result
            mask = np.array(models["selected"]) == name
            residual[mask] = predict(model, features)[mask]
        # A diagnostic of remaining motion in a demonstration, never a target.
        result.update(stage=stage, remaining_native=residual.tolist())
        return result


def replay(root, folder):
    from track1.stack_demos import episodes
    observer = StackObserver(folder)
    stages = {r["episode"]: r for r in json.loads((folder/"stages.json").read_text())}
    cache = np.load(folder/"wrist.npy")
    rows = []
    for i, _, q, _ in episodes(root):
        row = stages[i]
        if row["split"] != "test":
            continue
        observer.reset()
        frames = {int(f[1]): f[2:] for f in cache[cache[:,0] == i]}
        readings = {}
        for t, state in enumerate(q):
            reading = observer.observe_features(state, frames.get(t))
            if reading is not None:
                readings[t] = reading
        detected = [t for t,r in readings.items() if r["held"]]
        summary = dict(episode=i, held_frames=len(detected), labeled="close" in row)
        if "close" in row:
            l, u = row["close"], row["release"]
            summary.update(early=sum(t < l-12 for t in detected), late=sum(t > u+12 for t in detected),
                           misses=sum(not r["held"] for t,r in readings.items() if l+6 <= t < u-6),
                           delay=next((t-l for t in detected if l <= t < u), None))
            for stage, event in (("pick", l), ("seat", u)):
                target = np.median(q[event-2:event+1, :5], axis=0)
                errors = []
                for t, result in readings.items():
                    if 3 <= event-t <= 24:
                        y = target - q[t, :5]
                        available = result.get("stage") == stage
                        estimate = result["remaining_native"] if available else np.zeros(5)
                        errors.append([abs(y).mean(), abs(y-estimate).mean(), available])
                summary[stage] = np.mean(errors, axis=0).tolist()
        rows.append(summary)
    (folder/"replay.json").write_text(json.dumps(rows, indent=2))
    labeled = [r for r in rows if r["labeled"]]
    for stage in ("pick", "seat"):
        print(stage, "stationary / replay / coverage", np.mean([r[stage] for r in labeled], axis=0))
    print(len(labeled), "labeled, missed windows", sum(r["delay"] is None for r in labeled))
    print({key:sum(r[key] for r in labeled) for key in ("early","late","misses")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    replay(args.root, args.folder)
