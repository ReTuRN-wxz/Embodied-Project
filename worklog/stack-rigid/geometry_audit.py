"""Estimate recording consistency from contact proxies. Never exports arm commands."""
import numpy as np
from scipy.optimize import least_squares


def _transforms(frames, tip, angles):
    """Vectorized equivalent of ConsoleStack._tip_transform for offline fitting."""
    pose = np.repeat(np.eye(4)[None], len(angles), axis=0)
    for origin, joint in zip(frames, angles.T, strict=True):
        pose = pose @ origin
        c, s = np.cos(joint), np.sin(joint)
        rotation = np.stack([np.stack([c, -s], 1), np.stack([s, c], 1)], axis=1)
        pose[:, :, :2] = pose[:, :, :2] @ rotation
    return pose @ tip


def cross_validate(controller, anchors, wrist):
    """Compare held-out discrepancies with no fit, a geometry fit and wrist features.

    For calibration labels assume the initially observed red cube is still
    at pickup, and the carried red cube is over the initial green center at
    seating. Neither assumption is a measurement of the true object pose.
    """
    ids = np.array(sorted(i for i in anchors if i in wrist and all(
        wrist[i].get(stage) is not None for stage in ("close", "seat"))))
    if len(ids) < 25:
        raise ValueError("Insufficient recording coverage")
    joints = np.array([anchors[i][0] for i in ids])
    target = np.array([anchors[i][1] for i in ids]) * 1000
    raw = np.array([[wrist[i][s] for s in ("close", "seat")] for i in ids])
    nominal = 1000 * np.array([-controller.pickup_offset_m, 0., controller.pickup_height_m-.015])
    # Penalty scales for 5 angular zeros (degrees), base and tip displacements
    # (mm), and a linear tip adjustment (mm per 10 pixels).
    sigma = np.array([5.]*5 + [15., 10., 8., 8., 5., 10.] + [1.25]*9)
    models = {"nominal": 0, "translation": 3, "kinematic": 11, "kinematic_and_wrist": 20}
    errors = {name: np.full_like(target, np.nan) for name in models}

    for fold in range(5):
        test = ids % 5 == fold
        train = ~test
        features = (raw - np.median(raw[train], axis=(0, 1))) / 10

        def predict(x):
            q = np.deg2rad(joints + x[:5]).reshape(-1, 5)
            fk = _transforms(controller.frames, controller.tip_frame, q).reshape(-1, 2, 4, 4)
            offset = nominal + x[8:11] + features @ x[11:].reshape(3, 3)
            return ((fk[:, :, :3, :3] @ offset[..., None])[..., 0]
                    + 1000 * fk[:, :, :3, 3] + x[5:8])

        for name, n in models.items():
            params = np.arange(5, 8) if name == "translation" else np.arange(n)

            def residual(z):
                x = np.zeros(20)
                x[params] = z
                delta = (predict(x) - target)[train]
                return np.r_[delta.ravel()/3, x/sigma]

            x = np.zeros(20)
            if n:
                fit = least_squares(residual, np.zeros(n), loss="soft_l1", max_nfev=80)
                if not fit.success:
                    raise RuntimeError(f"Fit failed on fold {fold} for {name}")
                x[params] = fit.x
            errors[name][test] = (predict(x) - target)[test]

    report = {"episodes": len(ids), "fold_sizes": [int(sum(ids % 5 == j)) for j in range(5)]}
    for name, delta in errors.items():
        assert np.isfinite(delta).all()
        report[name] = {}
        for stage, diff in zip(("close", "seat"), delta.transpose(1, 0, 2), strict=True):
            xy = np.linalg.norm(diff[:, :2], axis=1)
            xyz = np.linalg.norm(diff, axis=1)
            report[name][stage] = dict(xy_p50_p90_mm=np.percentile(xy, [50, 90]).round(3).tolist(),
                                       xyz_p50_p90_mm=np.percentile(xyz, [50, 90]).round(3).tolist())
    return report
