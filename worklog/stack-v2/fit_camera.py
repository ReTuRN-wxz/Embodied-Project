"""Fit front_from_base from measured table points and rectified front pixels."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from track1.stack_v2 import intrinsics


def estimate(k, points):
    k = intrinsics(k)
    data = np.asarray(points, dtype=float)
    if data.ndim != 2 or data.shape[1] != 4 or len(data) < 6 or not np.isfinite(data).all():
        raise ValueError("Need at least six [x_m, y_m, u_px, v_px] rows")
    xy = data[:, :2]
    xy1 = np.c_[xy, np.ones(len(data))]
    if np.linalg.matrix_rank(xy1) < 3 or np.max(abs(xy)) > 1:
        raise ValueError("Use non-collinear points in metres relative to the right arm")
    pixels = data[:, 2:]
    uv = np.linalg.solve(k, np.c_[pixels, np.ones(len(data))].T).T
    design = []
    for point, (u,v,_) in zip(xy1, uv):
        design.extend([np.r_[point, np.zeros(3), -u*point], np.r_[np.zeros(3), point, -v*point]])
    if np.linalg.matrix_rank(design) < 8:
        raise ValueError("Degenerate calibration geometry")
    h = np.linalg.svd(design)[2][-1].reshape(3,3)
    h *= np.sign(h[2,2])*2 / sum(np.linalg.norm(h[:,:2], axis=0))
    rotation = np.column_stack([h[:,0], h[:,1], np.cross(h[:,0], h[:,1])])
    guess = np.r_[Rotation.from_matrix(rotation).as_rotvec(), h[:,2]]

    def pose(x):
        return np.column_stack([Rotation.from_rotvec(x[:3]).as_matrix(), x[3:]])

    def error(x):
        uvw = xy1 @ pose(x)[:, [0,1,3]].T @ k.T
        return (uvw[:,:2]/uvw[:,2:] - pixels).ravel()

    fit = least_squares(error, guess, loss="soft_l1")
    ex = pose(fit.x)
    residual = np.linalg.norm(fit.fun.reshape(-1,2), axis=1)
    if (not fit.success or max(residual) > 2 or np.any(xy1 @ ex[2,[0,1,3]] <= 0)
            or (-ex[:,:3].T @ ex[:,3])[2] <= 0):
        raise ValueError(f"Check point correspondences and axes. Worst residual {max(residual):.2f} px")
    return ex, residual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.measurements.read_text())
    intrinsics(cfg["wrist_K"])
    ex, err = estimate(cfg["front_K"], cfg.pop("table_points"))
    cfg["front_from_base"] = ex.tolist()
    with args.output.open("x") as file:
        json.dump(cfg, file, indent=2, allow_nan=False)
    print("Reprojection RMS and maximum (px)", np.sqrt(np.mean(err**2)), max(err))
