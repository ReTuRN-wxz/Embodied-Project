"""Offline Stack calibration. All measurements use the native course encoding."""
import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import median_filter

from track1.stack_rgb import cube_features


def episodes(root):
    info = json.loads((root / "meta/info.json").read_text())
    assert info["fps"] == 30 and info["features"]["action"]["names"][-1] == "gripper.pos"
    tables = {}
    for file in sorted(root.glob("meta/episodes/*/*.parquet")):
        for row in pq.read_table(file).to_pylist():
            path = root / info["data_path"].format(chunk_index=row["data/chunk_index"],
                                                  file_index=row["data/file_index"])
            if path not in tables:
                tables[path] = pq.read_table(path)
            table = tables[path]
            i = row["episode_index"]
            start = row["dataset_from_index"] - table["index"][0].as_py()
            data = table.slice(start, row["length"])
            assert (data["episode_index"].to_numpy() == i).all()
            assert np.array_equal(data["frame_index"].to_numpy(), np.arange(row["length"]))
            assert np.allclose(data["timestamp"].to_numpy(), np.arange(row["length"]) / 30, atol=1e-5)
            state, action = [np.array(data[k].to_pylist()) for k in ("observation.state", "action")]
            assert state.shape == action.shape == (row["length"], 6)
            assert np.isfinite(state).all() and np.isfinite(action).all()
            yield i, row, state, action


def intervals(mask):
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def stages(q, a):
    # The block resists closure. Reject transient tracking lag during the approach.
    g = median_filter(q[:, 5], 3)
    windows = [(l, r) for l, r in intervals((g - a[:, 5] > 4) & (a[:, 5] < 28))
               if r-l >= 12 and l >= 5 and max(g[:l]) > 35]
    if not windows:
        return {}
    l, r = max(windows, key=lambda w: w[1] - w[0])
    width = np.median(g[l+3:r-2])
    contact = np.flatnonzero(g[l:r] <= width + .5)
    if not len(contact):
        return {}
    c = l + contact[0]
    release = np.flatnonzero(g[r:] > width + 1)
    if not len(release):
        return {}
    u = r + release[0]
    # Lift and retreat inferred from the first sustained shoulder excursion.
    def excursion(t, end):
        candidates = np.flatnonzero(q[t:end, 1] < q[t, 1] - 1)
        return int(candidates[0]) if len(candidates) else None
    # Last time the arm was more than one native position unit from release.
    moving = np.flatnonzero(abs(q[c:u, :5] - q[u, :5]).max(axis=1) > 1)
    return dict(close=int(c), release=int(u), width=float(width),
                lift_delay=excursion(c, u), retreat_delay=excursion(u, len(g)),
                seat_delay=int(u-c-moving[-1]-1) if len(moving) else None,
                hold=int(u-c), gap=float(np.median(g[l:r]-a[l:r, 5])))


def video_features(root, camera, dest):
    # Decode each AV1 shard once, sampling every third frame at 10 Hz.
    info = json.loads((root / "meta/info.json").read_text())
    key = "observation.images." + camera
    prefix = "videos/" + key + "/"
    files = {}
    for i, row, q, a in episodes(root):
        path = root / info["video_path"].format(video_key=key, chunk_index=row[prefix+"chunk_index"],
                                               file_index=row[prefix+"file_index"])
        start = round(row[prefix+"from_timestamp"] * 30)
        for t in range(0, len(q), 3):
            files.setdefault(path, {})[start+t] = (i, t)
    records = []
    for path, lookup in files.items():
        with av.open(str(path)) as reader:
            for frame in reader.decode(video=0):
                index = round(frame.time * 30)
                if index not in lookup:
                    continue
                i, t = lookup.pop(index)
                values = cube_features(frame.to_ndarray(format="rgb24"))
                records.append([i, t, *values])
        assert not lookup, path
    np.save(dest / (camera+".npy"), np.array(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--camera", choices=["front", "wrist"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.camera:
        video_features(args.root, args.camera, args.out)
        return
    rows = [dict(episode=i, frames=len(q), split="test" if i%5 == 4 else "train", **stages(q, a))
            for i, _, q, a in episodes(args.root)]
    assert len(rows) == len({r["episode"] for r in rows}) == 100
    (args.out/"stages.json").write_text(json.dumps(rows, indent=2))
    for split in ("train", "test"):
        subset = [r for r in rows if r["split"] == split]
        for k in ("width", "gap", "hold", "lift_delay", "seat_delay", "retreat_delay"):
            x = [r[k] for r in subset if r.get(k) is not None]
            print(split, k, len(x), np.round(np.percentile(x, [10,25,50,75,90]), 3) if x else [])
        print("missing", [r["episode"] for r in subset if "close" not in r])


if __name__ == "__main__":
    main()
