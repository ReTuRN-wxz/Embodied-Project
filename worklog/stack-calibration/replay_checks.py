"""Regression checks for online/offline feature agreement on source frames."""
from pathlib import Path
import argparse
import json

import av
import numpy as np

from track1.stack_demos import episodes
from track1.stack_front import estimate
from track1.stack_replay import StackObserver


def check(root, folder):
    cached = np.load(folder/"wrist.npy")
    observer = StackObserver(folder)
    raw = StackObserver(folder)
    i, row, q, _ = next(episodes(root))
    features = cached[cached[:, 0] == i]
    path = root/"videos/observation.images.wrist/chunk-000/file-000.mp4"
    with av.open(str(path)) as video:
        for t, frame in enumerate(video.decode(video=0)):
            if t >= len(q):
                break
            f = features[t//3, 2:] if t%3 == 0 else None
            image = frame.to_ndarray(format="rgb24") if t%3 == 0 else None
            assert observer.observe_features(q[t], f) == raw.update(q[t], image)
    assert len(features) == (len(q)+2)//3
    with av.open(str(root/"videos/observation.images.front/chunk-000/file-000.mp4")) as video:
        initial = []
        for t, frame in enumerate(video.decode(video=0)):
            if t%3 == 0:
                initial.append(frame.to_ndarray(format="rgb24"))
            if t == 9:
                break
    profile = json.loads((folder/"front_model.json").read_text())
    refs = estimate(profile, initial)
    assert all(value is not None and len(value) == 4 for value in refs.values())
    assert estimate(profile, [np.zeros_like(initial[0])]*4) == dict(pick=None, seat=None)
    observer.reset()
    assert not observer.present and not observer.votes and not observer.history
    assert observer.update(q[0], np.zeros((480,640,3), np.uint8))["held"] is False
    stages = json.loads((folder/"stages.json").read_text())
    assert len(stages) == 100 and sum(s["frames"] for s in stages) == 24883
    assert set(r["episode"] for r in stages if "close" not in r) == {19, 91}
    assert np.median([r["seat_delay"] for r in stages if r["split"] == "train" and "close" in r]) == 9
    replay = json.loads((folder/"replay.json").read_text())
    assert [r["episode"] for r in replay] == list(range(4, 100, 5))
    labeled = [r for r in replay if r["labeled"]]
    assert len(labeled) == 19 and all(r["delay"] is not None for r in labeled)
    for stage in ("pick", "seat"):
        baseline, predicted, coverage = np.mean([r[stage] for r in labeled], axis=0)
        assert 0 < predicted < baseline and .9 < coverage <= 1.
    print("Passed raw wrist replay, observation reset, counts, stage and timing checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    check(args.root, args.folder)
