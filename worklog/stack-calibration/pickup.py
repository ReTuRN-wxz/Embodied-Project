"""Rank pickup by observable aperture changes. Use simulator poses only for audit."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def metrics(path):
    rows = json.loads(path.read_text())
    data = []
    for row in rows:
        phases = {s["phase"]: s for s in row.get("stages", [])}
        if "lift" not in phases:
            continue
        close, lift = phases["close"], phases["lift"]
        delta = abs(lift["q"][-1] - close["q"][-1])
        pitch = Rotation.from_quat(np.roll(lift["rotation"],-1)).as_matrix()[2,2]
        tilt = np.rad2deg(np.arccos(np.clip(pitch,-1,1)))
        data.append([delta, tilt, lift["red"][2]*1000, lift["grasp"]])
    if not data:
        return dict(total=len(rows), completed=0, stable=0)
    drift, tilt, height, grasp = np.array(data).T
    return dict(total=len(rows), completed=len(data), stable=int(sum(drift < .03)),
                median_drift=round(float(np.median(drift)), 4),
                median_tilt=round(float(np.median(tilt)), 2),
                median_height=round(float(np.median(height)), 2),
                lifted=int(sum((height>35) & (grasp==1))))


if __name__ == "__main__":
    for path in map(Path, sys.argv[1:]):
        print(path.stem, metrics(path))
