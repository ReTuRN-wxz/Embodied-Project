"""Run the standard evaluator with a known XY error in the estimator only."""
import importlib
import sys
import numpy as np

task = sys.argv.pop(1)
if task not in {"lift","stack","sort"}:
    raise ValueError(task)
e = importlib.import_module("track1.evaluate_"+task)


def shift(t):
    t = t.copy()
    t[:,3] -= t[:,:2] @ np.array([.002,-.002])
    return t


if task=="lift":
    original = e.FrontCubeLocator
    e.FrontCubeLocator = lambda k,t: original(k,shift(t))
else:
    original = e.front_calibration

    def calibration(env):
        k,t = original(env)
        return k,shift(t)

    e.front_calibration = calibration

e.main()
