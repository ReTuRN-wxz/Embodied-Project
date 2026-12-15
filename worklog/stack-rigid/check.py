"""Deterministic Stack tracking checks. No renderer, robot or course data required."""
from types import SimpleNamespace
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.arm_spec import CUBE_HALF
from track1.front_cube import FrontCubeLocator
from track1.front_policy import CameraStack
from track1.stack_tracking import (
    green_pose, reproject_center, retry_wrist, seating_shift, silhouette_overlap,
    transfer_target, wrist_center,
)


def frame(locator, pose, color):
    corners = (locator.corners - [0, 0, CUBE_HALF]) @ pose[:3, :3].T + pose[:3, 3]
    uv = locator._project(corners, locator.intrinsics, locator.world_to_camera)
    planes = ConvexHull(uv).equations
    rows, cols = np.indices((480, 640))
    mask = np.ones(rows.shape, bool)
    for a, b, c in planes:
        mask &= a * (cols + .5) + b * (rows + .5) + c <= 0
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[mask] = color
    return image


def support():
    k = np.array([[330., 0, 320], [0, 330., 240], [0, 0, 1.]])
    ex = np.array([[0, 1., 0, -.16], [1., 0, 0, -.25], [0, 0, -1., .39]])
    loc = FrontCubeLocator(k, ex)
    p = SimpleNamespace(locator=loc)
    pose = np.eye(4)
    pose[:3, 3] = [.219, -.042, .015]
    for yaw in [-.58, 0., .29, .7]:
        pose[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
        image = frame(loc, pose, [10, 180, 30])
        xy, score = green_pose(p, image)
        assert score >= .90 and np.linalg.norm(xy - pose[:2, 3]) < .0007
        masked = image.copy()
        masked[:int(np.median(np.where(masked[:, :, 1])[0])), :] = 0
        assert silhouette_overlap(loc, masked, "green", xy, yaw) < .70
        assert green_pose(p, masked)[1] < .8
        payload = BytesIO()
        Image.fromarray(image).save(payload, format="JPEG", quality=70)
        payload.seek(0)
        with Image.open(payload) as decoded:
            compressed = np.array(decoded)
        before = compressed.copy()
        xy, score = green_pose(p, compressed)
        assert score >= .80 and np.linalg.norm(xy-pose[:2, 3]) < .001
        np.testing.assert_array_equal(before, compressed)
    assert green_pose(p, np.zeros_like(image)) == (None, 0.)
    shifted = k.copy()
    shifted[:2, 2] += [1.8, -1.7]
    corrected = FrontCubeLocator(shifted, ex)
    center = reproject_center(loc, corrected, xy)
    prior = loc._project(np.array([[*xy, .015]]), k, ex)
    actual = loc._project(np.array([[*center, .015]]), shifted, ex)
    np.testing.assert_allclose(prior, actual)
    shifted[:2, 2] += 30
    assert reproject_center(loc, FrontCubeLocator(shifted, ex), xy) is None


def pickup():
    k = np.array([[612., 0., 320.], [0., 612., 240.], [0., 0., 1.]])
    ex = np.array([[1., 0, 0, -.21], [0, -1., 0, .03], [0, 0, -1., .12]])
    locator = FrontCubeLocator(k, ex)
    pose = np.eye(4)
    pose[:3, 3] = [.215, .025, .015]
    xy = pose[:2, 3]
    for delta in [-.031, .029]:
        pose[:3, :3] = Rotation.from_euler("z", delta).as_matrix()
        rgb = frame(locator, pose, [220, 35, 35])
        center = retry_wrist(locator, rgb, k, ex, xy + [.002, -.002], 0.)
        assert center is not None and np.linalg.norm(center-xy) < .00025
    assert retry_wrist(locator, np.zeros_like(rgb), k, ex, xy, 0.) is None


def tracking():
    k = np.array([[515., 0., 320.], [0., 515., 240.], [0., 0., 1.]])
    ex = np.c_[Rotation.from_euler("x", 25., degrees=True).as_matrix(),
               [.0079, .02178, .0434]]
    loc = FrontCubeLocator(k, ex)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [179.7, -1.5, 179.6], degrees=True).as_matrix()
    pose[:3, 3] = [-.0176, -.0002, .0127]
    image = frame(loc, pose, [190, 25, 25])
    assert np.any(image[-1]) and np.any(image[:, 0])
    prior = pose.copy()
    for dx in [-.0023, .0015]:
        prior[:3, 3] = pose[:3, 3] + [dx, -.0004, -.0005]
        original = prior.copy()
        result = wrist_center(loc, image, k, ex, prior)
        assert result is not None and np.linalg.norm(result[:3, 3] - pose[:3, 3]) < .00025
        np.testing.assert_array_equal(result[:3, :3], prior[:3, :3])
        np.testing.assert_array_equal(prior, original)

    other = pose.copy()
    other[0, 3] += .012
    wrong = frame(loc, other, [190, 25, 25])
    assert wrist_center(loc, wrong, k, ex, pose) is None
    assert wrist_center(loc, image, k, np.eye(3, 4), pose) is None
    blank = np.zeros_like(image)
    assert wrist_center(loc, blank, k, ex, pose) is None
    policy = object.__new__(CameraStack)
    policy.locator, policy.wrist_intrinsics, policy.wrist_from_tip = loc, k, ex
    policy.rigid_tracking = True
    tip = np.eye(4)
    tip[:3, :3] = Rotation.from_euler("y", -.2).as_matrix()
    tip[:3, 3] = [.18, -.03, .12]
    held = policy._read_held({"image": {"wrist": blank}}, tip, prior)
    np.testing.assert_allclose(held, tip @ prior)
    held = policy._read_held({"image": {"wrist": image}}, tip, prior)
    np.testing.assert_allclose(held[:3, :3], (tip @ prior)[:3, :3])
    assert np.linalg.norm((held - tip @ pose)[:3, 3]) < .00025

    # Rolling between the two jaws changes both the outline and its center.
    for angle in [.18, -.16]:
        slipped = pose.copy()
        slipped[:3, :3] = Rotation.from_euler("y", angle).as_matrix() @ pose[:3, :3]
        slipped[:3, 3] += [-.0004, -.0001, .003]
        rgb = frame(loc, slipped, [190, 25, 25])
        estimate = wrist_center(loc, rgb, k, ex, pose)
        assert estimate is not None
        delta = Rotation.from_matrix(estimate[:3, :3] @ slipped[:3, :3].T)
        assert delta.magnitude() < .01
        assert np.linalg.norm(estimate[:3, 3] - slipped[:3, 3]) < .00025

    # A large apparent rotation around the other axes is not a pitch slip.
    wrong = pose.copy()
    wrong[:3, :3] = Rotation.from_rotvec([.09, .18, .05]).as_matrix() @ pose[:3, :3]
    assert wrist_center(loc, frame(loc, wrong, [210, 25, 25]), k, ex, pose) is None


def transfer():
    # The second solve is permitted only when the first one flips the wrist.
    seed = np.zeros(5)
    flip = np.r_[np.zeros(4), np.pi*.8]
    limit = np.ones(5)
    attempts = []

    def fit(residual, q, upper):
        np.testing.assert_array_equal(q, seed)
        vector = residual(q)
        np.testing.assert_allclose(vector[:3], [-.23, .03, -.090 if upper is None else -.048])
        np.testing.assert_array_equal(vector[3:], np.zeros(4))
        attempts.append(upper)
        return np.zeros(5), fit.distance

    policy = SimpleNamespace(_tip_transform=lambda q: np.eye(4), _fit=fit,
                             _solve_held_position=lambda *a, **k: (flip, .001),
                             rigid_tracking=False)

    def solve(upper):
        target = [.23, -.03, .115 if upper is None else .048]
        result = transfer_target(policy, np.eye(4), np.eye(4), target, seed, upper)
        assert target[2] == (.115 if upper is None else .048)
        return result[0][4]

    assert solve(None) == flip[4] and not attempts
    policy.rigid_tracking = True
    fit.distance = .002
    assert solve(None) == 0 and attempts[-1] is None
    assert solve(limit) == 0 and attempts[-1] is limit
    fit.distance = .007
    assert solve(limit) == flip[4]
    fit.distance = .023
    assert solve(None) == flip[4]
    flip[4] = np.pi / 2
    assert solve(None) == flip[4] and len(attempts) == 4

    radial = np.array([1., 0.])
    np.testing.assert_array_equal(seating_shift(np.zeros(2), radial, .001), [0., 0.])
    np.testing.assert_array_equal(seating_shift(np.array([-.08, 0]), radial, .001), [0., 0.])
    for outward in (.001, .02, .12, .5):
        shift = seating_shift(np.array([outward, 0]), radial, .001)
        assert shift[1] == 0 and 0 < shift[0] <= .002
    np.testing.assert_allclose(seating_shift(np.array([-.5, 0]), radial, .001), [-.002, 0.])


if __name__ == "__main__":
    support()
    pickup()
    tracking()
    transfer()
    print("Passed support, compression, reprojection, pickup yaw, clipped wrist, slip, transfer and seating checks.")
