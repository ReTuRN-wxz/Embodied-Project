"""Audit Sort front images and estimate separate jaw profiles from demonstrations."""
import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from track1.front_cube import FrontCubeLocator
from track1.stack_demos import intervals
from track1.stack_v2 import ConsoleLocator


def recordings(root):
    tables = [pq.read_table(f) for f in sorted(root.glob("data/*/*.parquet"))]
    ids = np.concatenate([t["episode_index"].to_numpy() for t in tables])
    q, a = [np.concatenate([np.array(t[key].to_pylist()) for t in tables])
            for key in ("observation.state", "action")]
    if q.shape != a.shape or q.shape[1] != 12 or not np.isfinite([q, a]).all():
        raise ValueError("Expected finite, paired 12-column Sort states and actions")
    return ids, q, a


def estimate(ids, states, actions):
    results = {}
    for side, j in (("left", 5), ("right", 11)):
        rows = []
        for i in np.unique(ids):
            g = states[ids == i, j]
            c = actions[ids == i, j]
            # Ignore the left gripper's large idle tracking error at reset.
            spans = [(s, e) for s, e in intervals((g-c > 4) & (g > 23) & (c < 26))
                     if e-s >= 10 and s > 5 and e < len(g) and max(g[:s]) > 33]
            if not spans:
                continue
            s, e = max(spans, key=lambda p: p[1]-p[0])
            rows.append([i, np.median(g[s+3:e-3]), np.median(c[s+3:e-3]),
                         max(g[:s]), max(g[e:])])
        rows = np.asarray(rows)
        train = rows[rows[:,0] % 5 != 4]
        replay = rows[rows[:,0] % 5 == 4]
        width, close, approach, release = np.median(train[:,1:], axis=0)
        margin = max(1., 2 * np.ptp(np.percentile(train[:,1], [25,75])))
        results[side] = dict(train=len(train), replay=len(replay), width=width, close=close,
                             approach=approach, release=release, band=[width-margin, width+margin],
                             replay_in_band=int(np.sum(abs(replay[:,1]-width) <= margin)))
    return results


def front_audit(root):
    info = json.loads((root / "meta/info.json").read_text())
    key = "observation.images.front"
    prefix = "videos/"+key+"/"
    files = {}
    for meta in sorted(root.glob("meta/episodes/*/*.parquet")):
        for r in pq.read_table(meta).to_pylist():
            file = root / info["video_path"].format(video_key=key, chunk_index=r[prefix+"chunk_index"],
                                                     file_index=r[prefix+"file_index"])
            for t in (0, 3):
                files.setdefault(file, {})[round(r[prefix+"from_timestamp"]*30)+t] = (r["episode_index"], t)
    stats = []
    for file, needed in files.items():
        with av.open(str(file)) as video:
            video.streams.video[0].thread_type = "AUTO"
            for f in video.decode(video=0):
                pos = round(f.time * 30)
                if pos not in needed:
                    continue
                i, t = needed.pop(pos)
                rgb = f.to_ndarray(format="rgb24")
                boxes = [ConsoleLocator._bounds(rgb, c) for c in ("red", "green")]
                old = FrontCubeLocator._bounds(rgb, "red")
                delta = None
                if boxes[0] is not None and old is not None:
                    d = boxes[0] - old
                    delta = np.linalg.norm((d[:2]+d[2:])/2)
                stats.append(dict(episode=i, frame=t, both=all(b is not None for b in boxes),
                                  red_center_change_px=delta))
            assert not needed
    return sorted(stats, key=lambda x: (x["episode"], x["frame"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/eai/sort"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids, q, a = recordings(args.data)
    profiles = estimate(ids, q, a)
    print(len(q), profiles, flush=True)
    stats = front_audit(args.data)
    args.out.mkdir(parents=True)
    (args.out / "jaws.json").write_text(json.dumps(profiles, indent=2))
    (args.out / "front.json").write_text(json.dumps(stats, indent=2))
    for t in (0, 3):
        rows = [r for r in stats if r["frame"] == t]
        print(t, len(rows), sum(r["both"] for r in rows),
              sum((r["red_center_change_px"] or 0) > 5 for r in rows))
