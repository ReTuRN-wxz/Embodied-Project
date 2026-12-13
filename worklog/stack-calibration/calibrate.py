"""Select a pickup profile using only post-release visual estimates."""
import argparse
import json
from pathlib import Path
from statistics import median


def visual_error(verdict):
    # Unobserved attempts must count against the profile, including early stops.
    if (abs(verdict.get("height_mm", 0) - 30) <= 2
            and verdict.get("tilt_deg", 90) < 8):
        return verdict.get("xy_mm", float("inf"))
    return float("inf")


def compare(paths):
    profiles = {}
    for path in paths:
        rows = json.loads(path.read_text())
        errors = {r["seed"]: visual_error(r.get("verdict", {})) for r in rows}
        if len(errors) != len(rows) or not rows:
            raise ValueError(f"{path}: expected unique, nonempty seeds")
        profiles[path] = errors
    common = set.intersection(*(set(e) for e in profiles.values()))
    if not common:
        raise ValueError("No matched starts")
    print("Matched starts", sorted(common))
    scores = {}
    for path, errors in profiles.items():
        values = [errors[s] for s in common]
        centered = sum(v <= 4 for v in values)
        scores[path] = (-centered, median(values))
        print(path, centered, "/", len(common), "visual passes, median mm", median(values))
    return min(scores, key=scores.get)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", type=Path)
    print("Selected", compare(parser.parse_args().profiles))
