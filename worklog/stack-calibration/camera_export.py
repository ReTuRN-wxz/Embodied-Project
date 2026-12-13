"""Compare a fixed Stack controller with and without front recentering."""
import csv
from pathlib import Path
from statistics import median
import sys

from summary import load


def summarize(root):
    for dx, dy, reference, trial in (
        (0, 0, "camrefnormal", "camnormal"),
        (4, 0, "camref4y0", "camhold4y0"),
        (0, 4, "camref0y4", "camhold0y4"),
        (-2, -2, "camref-2y-2", "camhold-2y-2"),
    ):
        a, b = [load(root / (name + ".json")) for name in (reference, trial)]
        assert a.keys() == b.keys() == set(range(7500, 7600))
        result = dict(dx=dx, dy=dy, n=len(b))
        for label, rows in (("off", a), ("on", b)):
            result[label] = sum(r["final"] for r in rows.values())
            result[label+"_median_mm"] = round(median(r["final_mm"] for r in rows.values()), 4)
            result[label+"_max_steps"] = max(r["steps"] for r in rows.values())
        result["gain"] = sum(not a[i]["final"] and b[i]["final"] for i in b)
        result["loss"] = sum(a[i]["final"] and not b[i]["final"] for i in b)
        result["steps_changed"] = sum(a[i]["steps"] != b[i]["steps"] for i in b)
        yield result


if __name__ == "__main__":
    rows = list(summarize(Path(sys.argv[1])))
    with Path(__file__).with_name("camera.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
