"""Verify the final policies against their fixed regression suites.

Without arguments this reads the checked-in tables only. Supplying both sets
of reports additionally checks identical initial geometry, model, cameras
and environment settings before computing a table.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from paired import RESULT, check_positions, check_run, verify_wrist


# suite, directory prefix, three first seeds, length, previous CSV data columns
TESTS = {
    "confirm": ("robust", (21000, 22000, 23000), 300, "after"),
    "stress": ("extra", (28000, 29000, 30000), 300, "extra"),
    "encoder": ("tracked", (32000, 33000, 34000), 100, "after"),
}


def read_table(name):
    with (RESULT / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify(directory, name, start, bias):
    prefix, _, count, _ = TESTS[name]
    path = directory / f"{prefix}{start}" / "metrics.json"
    # run_pairs.sh names its updated policy folders confirmafter.
    if name == "confirm" and not path.exists():
        path = directory / f"confirmafter{start}" / "metrics.json"
    run = check_run(path, start, count, bias, True)
    rotated = name != "confirm"
    verify_wrist(run["front_calibration"], rotated, bias/2 if rotated else 0)
    if rotated:
        for attempt in run["attempts"]:
            check_positions(attempt)
    return run


def collect(previous, current):
    for name, (_, starts, count, tag) in TESTS.items():
        table = read_table(name)
        assert len(table) == count * len(starts)
        for index, (start, bias) in enumerate(zip(starts, (0, 2, -2), strict=True)):
            old, new = [verify(d, name, start, bias) for d in (previous, current)]
            for key in ("versions", "config", "front_calibration", "joint_order", "urdf_sha256"):
                assert old[key] == new[key], (name, start, key)
            for j, (a, b) in enumerate(zip(old["attempts"], new["attempts"], strict=True)):
                stored = table[index*count + j]
                assert int(stored["seed"]) == a["seed"] and stored[tag] == a["outcome"]
                assert abs(float(stored[tag+"_mm"]) - a["center_error_m"]*1000) < .000051
                for key in ("initial_red_position_m", "initial_green_position_m", "seed"):
                    assert a[key] == b[key], (name, a["seed"], key)
                yield dict(suite=name, seed=b["seed"], dx_mm=bias, outcome=b["outcome"],
                           error_mm=round(b["center_error_m"] * 1000, 4), steps=b["steps"])


def summarize(rows):
    assert len(rows) == sum(len(starts) * count for _, starts, count, _ in TESTS.values())
    for name, (_, starts, count, tag) in TESTS.items():
        part = [r for r in rows if r["suite"] == name]
        expected = [(s+i, b) for s, b in zip(starts, (0, 2, -2), strict=True) for i in range(count)]
        assert [(int(r["seed"]), int(r["dx_mm"])) for r in part] == expected
        old = read_table(name)
        assert [r["seed"] for r in part] == [r["seed"] for r in old]
        prev = np.array([r[tag] == "success" for r in old])
        success = np.array([r["outcome"] == "success" for r in part])
        errors = np.array([float(r["error_mm"]) for r in part])
        ticks = np.array([int(r["steps"]) for r in part])
        assert np.all((0 <= ticks) & (ticks <= 700)) and np.all(errors[success] <= 4.)
        print(name, f"{prev.sum()} -> {success.sum()}/{len(part)}", "by group",
              success.reshape(3, -1).sum(axis=1).tolist(), "gains", sum(~prev & success),
              "regressions", sum(prev & ~success), "failed", [r["seed"] for r in part if r["outcome"] != "success"])
        print("center error p50/p95/max mm", np.percentile(errors, [50, 95, 100]).round(3),
              "steps median/max", np.percentile(ticks, [50, 100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path, default=RESULT/"regression.csv")
    args = parser.parse_args()
    if bool(args.previous) != bool(args.runs):
        parser.error("Provide both --previous and --runs or neither")
    if args.runs:
        results = list(collect(args.previous, args.runs))
        with args.output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    with args.output.open(newline="") as stream:
        summarize(list(csv.DictReader(stream)))
