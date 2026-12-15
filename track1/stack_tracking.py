"""Stack pose updates from RGB silhouettes and a rigid grasp in tool coordinates."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.arm_spec import CUBE_HALF
from track1.stack_inspection import _edges, fit_observed_cube


def silhouette_overlap(locator, rgb, color, xy, yaw):
    """Approximate mask IoU with a 30 mm cube resting on the table."""
    if xy is None:
        return 0.
    pixels = locator._colored_pixels(rgb, color)
    if pixels is None:
        return 0.
    corners = Rotation.from_euler("z", yaw).apply(locator.corners) + [*xy, 0.]
    uv = locator._project(corners, locator.intrinsics, locator.world_to_camera)
    hull = ConvexHull(uv)
    planes = hull.equations
    inside = np.count_nonzero((pixels @ planes[:, :2].T + planes[:, 2]).max(axis=1) <= 0)
    # ConvexHull.volume is the continuous area in 2D. Round-off and raster
    # sampling can put a few more pixel centers inside the polygon.
    return min(1., inside / max(len(pixels) + hull.volume - inside, 1.))


def green_pose(policy, rgb):
    """Return a planar support center and its silhouette agreement."""
    locator = policy.locator
    seed = locator.locate(rgb, "green", max_residual_px=10)
    if seed is None:
        return None, 0.
    view = (rgb, locator.intrinsics, locator.world_to_camera)
    fit = fit_observed_cube(policy, [view], "green", seed, tabletop=True)
    if fit is not None and np.linalg.norm(fit[:2] - seed) < .009:
        return fit[:2], silhouette_overlap(locator, rgb, "green", fit[:2], fit[2])
    return seed, silhouette_overlap(locator, rgb, "green", seed, 0.)


def wrist_center(locator, image, intrinsics, wrist_from_tip, prior):
    """Refine translation only. Both prior and result are cube poses in the tip frame.

    The grasp fixes the heading and the table fixes the initial up vector.
    A close wrist image resolves small translations, but fitting a free
    orientation from a clipped outline can tip the block during placement.
    Reject poor fits and leave the caller's kinematic prediction untouched.
    """
    edges = _edges(locator, image, "red")
    if edges is None or len(edges) < 36:
        return None
    points = (locator.corners - [0., 0., CUBE_HALF]) @ prior[:3, :3].T + prior[:3, 3]
    if (points @ wrist_from_tip[2, :3] + wrist_from_tip[2, 3]).min() < .015:
        return None

    def residual(delta_mm):
        uv = locator._project(points + delta_mm / 1000, intrinsics, wrist_from_tip)
        planes = ConvexHull(uv).equations
        # Pixel centers lie just inside the silhouette. Only measured edges
        # vote, so the image border cannot become a fictitious cube edge.
        distance = (edges @ planes[:, :2].T + planes[:, 2]).max(axis=1) + .45
        return np.r_[distance, delta_mm * 2]

    fit = least_squares(residual, np.zeros(3), bounds=(-5., 5.), loss="soft_l1",
                        f_scale=1.5, max_nfev=25)
    if (not fit.success or np.percentile(abs(fit.fun[:-3]), 75) > 2
            or np.linalg.norm(fit.x) > 4.5):
        return None
    measured = prior.copy()
    measured[:3, 3] += fit.x / 1000
    return measured
