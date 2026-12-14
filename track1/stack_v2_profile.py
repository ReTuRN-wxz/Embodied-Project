"""Estimate Stack jaw targets in the console's percent units from training episodes."""
import argparse
import json
from pathlib import Path

import numpy as np


def fit(root):
    from track1.stack_demos import episodes, stages
    data = []
    for i, _, q, a in episodes(root):
        if i % 5 == 4:
            continue
        r = stages(q, a)
        if not r:
            continue
        c, u = r["close"], r["release"]
        data.append([np.median(a[c+3:u-3, 5]), r["width"], max(q[:c, 5]),
                     max(q[u:, 5]), r["seat_delay"]])
    if len(data) < 10:
        raise ValueError("Too few paired training demonstrations")
    x = np.asarray(data, dtype=float)
    close, width, approach, release, wait = np.nanmedian(x, axis=0)
    q1, q3 = np.percentile(x[:, 1], [25, 75])
    margin = 2 * (q3 - q1)
    return dict(train=len(data), close=float(close), width=float(width),
                band=[float(q1-margin), float(q3+margin)], approach=float(approach),
                release=float(release), settle_steps=int(wait))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(fit(parser.parse_args().root), indent=2, allow_nan=False))
