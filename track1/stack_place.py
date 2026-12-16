"""Relative RGB positioning during Stack placement. Lengths in metres."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from track1.arm_spec import CUBE_HALF
from track1.scripted_lift import Waypoint
from track1.stack_inspection import _edges


def locate_red(locator, rgb, centre, attitude, supported):
    """Front silhouette with a height prior, tightened by support after seating."""
    pixels = _edges(locator, rgb, "red")
    if pixels is None or len(pixels) < 36 or np.ptp(pixels, axis=0).min() < 15:
        return None
    try:
        sides = ConvexHull(pixels).equations
        edge = (pixels @ sides[:, :2].T + sides[:, 2]).max(axis=1)
        pixels = pixels[edge >= -1.1]
    except QhullError:
        return None
    if len(pixels) < 28:
        return None
    cube = locator.corners - [0., 0., CUBE_HALF]
    centre = np.asarray(centre, dtype=float)

    def geometry(x):
        rotation = Rotation.from_rotvec(x[2:5]).as_matrix() @ attitude
        # When supported, use the lowest vertex rather than assuming a flat pose.
        z = 2*CUBE_HALF + CUBE_HALF * np.abs(rotation[2]).sum() if supported else centre[2] + .001*x[5]
        pos = np.r_[centre[:2] + .001*x[:2], z]
        return pos, rotation

    def residual(x):
        pos, rot = geometry(x)
        uv = locator._project(cube @ rot.T + pos, locator.intrinsics, locator.world_to_camera)
        edges = ConvexHull(uv).equations
        distances = (pixels @ edges[:, :2].T + edges[:, 2]).max(axis=1) + .5
        # A finger can obscure a red edge. The outliers mostly lie inside.
        priors = [*(x[2:5]*7.), *(rot[:2, 2]*5.)]
        if not supported:
            priors.append(.75*x[5])
        return np.concatenate((distances, priors))

    limit = np.array([20., 20., .32, .32, .4] + ([] if supported else [8.]))
    initial = np.zeros(len(limit))
    approximate = .5 * (pixels.min(axis=0) + pixels.max(axis=0))
    ray = locator.pixel_to_world_ray @ [*approximate, 1]
    start_z = .046 if supported else centre[2]
    if ray[2] > -.001:
        return None
    initial[:2] = np.clip(1000 * (locator.camera_origin[:2] + ray[:2] *
                          ((start_z-locator.camera_origin[2])/ray[2]) - centre[:2]), -17., 17.)
    try:
        def solve(seed):
            return least_squares(residual, seed, bounds=(-limit, limit), loss="soft_l1",
                                 f_scale=.65, x_scale="jac", max_nfev=20, ftol=1.e-5)

        sol = solve(initial)
        # In an oblique view a false tilt can be exchanged for depth.
        # Retry either yaw direction when the solution hits its bounds.
        if not sol.success or np.max(abs(sol.x / limit)) > .94:
            alternatives = [sol]
            for yaw in (-.2, .2):
                seed = initial.copy()
                seed[4] = yaw
                alternatives.append(solve(seed))
            sol = min(alternatives, key=lambda s: s.cost if s.success else np.inf)
            if np.max(abs(sol.x / limit)) > .985:
                return None
    except (ValueError, QhullError, np.linalg.LinAlgError):
        return None
    quality = float(np.percentile(abs(sol.fun[:len(pixels)]), 75))
    if not sol.success or not np.isfinite(quality) or quality > 1.2:
        return None
    pos, rot = geometry(sol.x)
    return pos, rot, quality


def locate_green(locator, rgb, goal):
    """Track the visible outer edges, excluding boundaries underneath red."""
    pixels = _edges(locator, rgb, 'green')
    if pixels is None or len(pixels) < 26 or np.ptp(pixels, axis=0).min() < 10:
        return None

    def residual(x):
        corners = Rotation.from_euler('z', x[2]).apply(locator.corners)
        corners += [*(goal + x[:2] * .001), 0.]
        uv = locator._project(corners, locator.intrinsics, locator.world_to_camera)
        edges = ConvexHull(uv).equations
        return (pixels @ edges[:, :2].T + edges[:, 2]).max(axis=1) + .5

    try:
        limit = np.array([13., 13., .79])
        fit = least_squares(residual, np.zeros(3), bounds=(-limit, limit),
                            loss='soft_l1', f_scale=.8, x_scale='jac', max_nfev=18, ftol=1.e-5)
        if (not fit.success or np.percentile(abs(fit.fun), 75) > .95
                or np.linalg.norm(fit.x[:2]) > 12
                or np.linalg.svd(fit.jac[:, :2], compute_uv=False)[-1] < 1.25):
            return None
    except (ValueError, QhullError, np.linalg.LinAlgError):
        return None
    return goal + .001 * fit.x[:2]


def _measure(policy, reading, goal, rotation, stage, z, supported=False):
    rgb = reading["image"]["front"]
    loc = policy.locator
    green = locate_green(loc, rgb, goal)
    red = locate_red(loc, rgb, np.r_[goal, z], rotation, supported)
    event = dict(stage=stage, green_visible=green is not None, red_visible=red is not None)
    policy.placement_log.append(event)
    if red is None:
        return None
    if green is None:
        green = goal
    elif np.linalg.norm(green - goal) < .001:
        green = .5 * (green + goal)
    else:
        # Preserve the last observed target if the fingers subsequently hide it.
        goal[:] = green
    radius = np.linalg.norm(green)
    if radius < .05:
        return None
    intercept, slope, transverse = policy.release_drift
    radial = np.clip(intercept + slope * (radius - .23), 0., .002)
    drift = (radial * green + transverse * np.array([-green[1], green[0]])) / radius
    delta = green - red[0][:2] - drift
    event.update(error_mm=(delta * 1000).tolist(), residual_px=red[2],
                 target_mm=(green * 1000).tolist(), red_mm=(red[0] * 1000).tolist())
    return delta


def _nudge(policy, observe, reference, angles, delta):
    """One translation in free space, keep the attitude, jaw and step limits."""
    length = np.linalg.norm(delta)
    if not .0005 <= length <= .014:
        return None
    move = delta * min(.87, .007 / length)
    for _ in range(3):
        new_ref = reference.copy()
        new_ref[:2, 3] += move
        q, residual = policy._vertical_target(new_ref, .008, angles)
        if residual <= .001 and np.max(abs(q - angles)) <= .16:
            break
        move *= .5
    else:
        return None
    policy.placement_log[-1]["move_mm"] = (1000 * move).tolist()
    yield Waypoint("place_correct", np.r_[q, 0.], 14)
    reading = observe()
    if not policy._has_grip(reading["state"]["right_arm"]):
        return None
    return new_ref, q, reading


def place(policy, observe, alignment, green):
    """Observe after each move and use a supported check before letting go."""
    ref, angles, _ = alignment
    green = green.copy()
    rotation = np.asarray(policy.last_alignment["rot"])
    reading = observe()
    if not policy._has_grip(reading["state"]["right_arm"]):
        return None
    delta = _measure(policy, reading, green, rotation, "above", .056)
    # Depth is weakly observed in this image. Ignore small apparent offsets.
    for _ in range(2):
        if delta is None or np.linalg.norm(delta) <= .0032:
            break
        result = yield from _nudge(policy, observe, ref, angles, delta)
        if result is None:
            return None
        ref, angles, reading = result
        previous = delta
        delta = _measure(policy, reading, green, rotation, "verify", .056)
        if delta is None or np.linalg.norm(delta) >= np.linalg.norm(previous) - .0005:
            break

    def monitor(frame, mm):
        error = _measure(policy, frame, green, rotation, "descent", .048 + mm * .001)
        return (error is not None and np.linalg.norm(error) > .0045
                and policy.placement_log[-1]["green_visible"])

    for attempt in range(2):
        actual = policy._tip_transform(reading["state"]["right_arm"][:5])
        seat = yield from policy._seat(observe, ref, angles, actual, monitor if not attempt else None)
        if seat is None:
            return None
        angles, height, supported = seat
        reading = observe()
        if not policy._has_grip(reading["state"]["right_arm"]):
            return None
        if supported:
            delta = _measure(policy, reading, green, rotation, "supported", .045, True)
        else:
            delta = np.asarray(policy.placement_log[-1]["error_mm"]) * .001
        if delta is None:
            # Contact can hide the outline. Require a reliable recent descent
            # view if this happens, and never release on an unverified retry.
            last = policy.placement_log[-2]
            if (not attempt and supported and last["stage"] == "descent"
                    and last["red_visible"] and "error_mm" in last
                    and np.linalg.norm(last["error_mm"]) <= 2.5):
                return angles
            return None
        if np.linalg.norm(delta) <= .003:
            return angles
        if attempt or np.linalg.norm(delta) > .012:
            return None
        # Confirm on a separate control interval. Never drag a supported cube.
        yield Waypoint("place_confirm", np.r_[angles, 0.], 4)
        reading = observe()
        if not policy._has_grip(reading["state"]["right_arm"]):
            return None
        check = _measure(policy, reading, green, rotation, "confirm", .048 + height, supported)
        if check is None or np.linalg.norm(delta - check) > .0015:
            return None
        if np.linalg.norm(check) <= .003:
            return angles if supported else None
        for z in np.linspace(height, .008, 5)[1:]:
            angles, error = policy._vertical_target(ref, z, angles)
            if error > .001:
                return None
            yield Waypoint("place_lift", np.r_[angles, 0.], 6)
            reading = observe()
            if not policy._has_grip(reading["state"]["right_arm"]):
                return None
        actual = policy._tip_transform(reading["state"]["right_arm"][:5])
        if abs(actual[2, 3] - (ref[2, 3] + .008)) > .003:
            return None
        result = yield from _nudge(policy, observe, ref, angles, .5 * (delta + check))
        if result is None:
            return None
        ref, angles, reading = result
        _measure(policy, reading, green, rotation, "raised", .056)
    return None
