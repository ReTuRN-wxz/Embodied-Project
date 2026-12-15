"""Episode-local visual feedback for RGB Stack, using observations only.

Fit a small *effective* kinematic correction from the wrist silhouette of a
stationary cube at several open-jaw poses. Joint offsets and a translation
share a regularized fit. These are not identifiable physical calibrations.
"""
import time
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from track1.scripted_lift import Waypoint
from track1.stack_inspection import _edges

# Internal fit units: degrees for the 5 joints, millimetres for the frame.
_LIMITS = np.array([3.] * 5 + [10.] * 3)
_PRIOR = np.array([1.] * 5 + [3.] * 3)


def sample(policy, reading):
    if not reading:
        return None
    frame = reading.get("image", {}).get("wrist")
    joints = reading.get("state", {}).get("right_arm")
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
            or joints is None or np.shape(joints) != (6,) or not np.isfinite(joints).all()):
        return None
    points = _edges(policy.locator, frame, "red")
    if points is None or len(points) < 40 or np.ptp(points, axis=0).min() < 40:
        return None
    return np.array(joints[:5], dtype=float), points


def _project(policy, corners, joints, x):
    tip = policy._nominal_tip(joints - np.deg2rad(x[:5])).astype(float)
    tip[:3, 3] += x[5:] * .001
    cam = policy.wrist_from_tip @ np.linalg.inv(tip)
    return policy.locator._project(corners, policy.wrist_intrinsics, cam)


def _profile(policy, samples, corners, x, linearize=False, coarse=False):
    errors, jac = [], []
    for joints, pixels in samples:
        uv = _project(policy, corners, joints, x)
        if linearize:
            duv = np.stack([(_project(policy, corners, joints, x + d) - uv) / .01
                            for d in .01 * np.eye(8)], axis=-1)
        if coarse:
            # Start with box centre motion when a large image displacement
            # would associate many points with the wrong silhouette edge.
            errors.append(.5 * (uv.min(0) + uv.max(0) - pixels.min(0) - pixels.max(0)))
            jac.append(.5 * (duv[uv.argmin(0), [0, 1]] + duv[uv.argmax(0), [0, 1]]))
            continue
        hull = ConvexHull(uv)
        normals = hull.equations[:, :2]
        distances = pixels @ normals.T + hull.equations[:, 2]
        face = distances.argmax(axis=1)
        # Samples are the centres of the inside boundary pixels.
        errors.append(distances[np.arange(len(face)), face] + .5)
        if linearize:
            # Differentiate the eight projected vertices only. Moving an edge
            # changes its signed distance by the normal motion interpolated
            # between the two endpoints at the foot of the perpendicular.
            # .01 deg/mm is above the noise floor of float32 FK.
            a, b = hull.simplices[face].T
            edge = uv[b] - uv[a]
            t = ((pixels - uv[a]) * edge).sum(1) / (edge * edge).sum(1)
            motion = duv[a] + t[:, None, None] * (duv[b] - duv[a])
            jac.append(-np.einsum('ni,nij->nj', normals[face], motion))
    return np.concatenate(errors), np.vstack(jac) if jac else None


def _cost(values):
    return float(np.percentile(np.abs(values), 75))


def fit(policy, samples, corners):
    # Bounded, iteratively reweighted Gauss-Newton with a zero-bias prior.
    x = np.zeros(8)
    start = _cost(_profile(policy, samples, corners, x)[0])
    if start < 1.6:
        return x, start, start
    regularizer = np.diag((1.5 / _PRIOR) ** 2)
    for iteration in range(7):
        e, j = _profile(policy, samples, corners, x, linearize=True,
                        coarse=(iteration == 0 and start > 8.))
        w = 1 / np.sqrt(1 + (e / 3.) ** 2)
        jt = j.T * w
        dx = np.linalg.solve(jt @ j + regularizer, -jt @ e - regularizer @ x)
        # Shorten steps as a unit to preserve direction close to bounds.
        x = np.clip(x + dx / max(1., np.max(np.abs(dx) / _LIMITS)), -_LIMITS, _LIMITS)
        if np.max(np.abs(dx)) < .01:
            break
    return x, start, _cost(_profile(policy, samples, corners, x)[0])


def update_at_clearance(policy, observe, red, yaw, samples, old_target):
    """Fit after two real observations and remeasure after each motion.

    A return value of None means abort. Do not continue descent on a
    failed correction, absent wrist contour or repeated image.
    """
    if (any(s is None for s in samples)
            or np.linalg.norm(samples[0][0] - samples[1][0]) < .015
            or np.array_equal(samples[0][1], samples[1][1])):
        policy.feedback_log.append(dict(status="no_pair"))
        return None
    corners = Rotation.from_euler("z", yaw).apply(policy.locator.corners) + [*red, 0.]
    last = old_target
    previous = policy._feedback_transform
    for _ in range(2):
        t = time.perf_counter()
        try:
            x, before, after = fit(policy, samples, corners)
            if previous is not None:
                # A later discrepancy must improve on the currently active
                # model. Fit from nominal so a new estimate replaces the old one.
                bias, shift = previous
                current = np.r_[np.rad2deg(bias), 1000 * shift]
                before = _cost(_profile(policy, samples, corners, current)[0])
        except (QhullError, ValueError, np.linalg.LinAlgError):
            policy.feedback_log.append(dict(status="invalid_fit"))
            return None
        entry = dict(before_px=before, fit_px=after, correction=x.tolist(),
                     fit_ms=round(1000 * (time.perf_counter() - t), 2))
        policy.feedback_log.append(entry)
        if not np.isfinite([before, after, *x]).all():
            entry["status"] = "invalid_fit"
            return None
        if before < 1.6 and len(samples) == 2:
            entry["status"] = "aligned"
            return last
        if after > 2.0 or after > .65 * before:
            entry["status"] = "unreliable"
            return None
        policy._feedback_transform = (np.deg2rad(x[:5]), x[5:] * .001)
        if policy._tip_transform(samples[-1][0])[2, 3] < .040:
            entry["status"] = "low_clearance"
            return None
        pickup, lift = policy._plan_pickup(red, yaw)
        if not pickup:
            entry["status"] = "unreachable"
            return None
        new = (pickup, lift)
        command = lift[-1].target[:5]
        # Stay above the object. Bound the change from the previous waypoint.
        if np.max(np.abs(command - last[1][-1].target[:5])) > .18:
            entry["status"] = "step_limit"
            return None
        yield Waypoint("visual_correct", np.r_[command, .60], 12)
        reading = observe()
        new_sample = sample(policy, reading)
        if new_sample is None or any(np.array_equal(new_sample[1], s[1]) for s in samples):
            entry["status"] = "lost"
            return None
        try:
            check = _cost(_profile(policy, [new_sample], corners, x)[0])
        except (QhullError, ValueError, np.linalg.LinAlgError):
            entry["status"] = "invalid_check"
            return None
        entry["verify_px"] = check
        if check < 2.0 and check < before:
            entry["status"] = "verified"
            return new
        entry["status"] = "not_converged"
        samples.append(new_sample)
        last = new
    return None
