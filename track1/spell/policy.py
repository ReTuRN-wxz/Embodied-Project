"""Calibrated front and wrist RGB + task prompt + joint feedback. No scene or seed access."""
from itertools import permutations
import re

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.arm_spec import CUBE_HALF
from track1.front_policy import CameraStack
from track1.scripted_lift import Waypoint
from . import FONT, FOUR_GOALS, GOALS, INFER, PARK, PITCH, WORDS, stencil
from .paint import FACE_GRID, paint_labels, read_ink


def blue_mask(rgb):
    red, green, blue = rgb.transpose(2, 0, 1)
    return (blue > 120) & (blue > 1.5*green) & (blue > 2.*red)


class Reader:
    read_print = staticmethod(read_ink)

    def __init__(self, intrinsics, extrinsics, blocks="classic"):
        self.painted = blocks == "course"
        self.projection = intrinsics.astype(float) @ extrinsics
        plane = self.projection[:, [0, 1, 3]].copy()
        plane[:, 2] += (.030 if self.painted else .0302) * self.projection[:, 2]
        self.inverse = np.linalg.inv(plane)

    def detect(self, rgb):
        return [(xy, errors) for xy, errors, _ in self.poses(rgb)]

    @staticmethod
    def _heading(xy):
        """Minimum-area rectangle on the calibrated top plane, modulo 90 degrees."""
        hull = xy[:, ConvexHull(xy.T).vertices]
        dx, dy = np.roll(hull, -1, axis=1) - hull
        angles = (np.arctan2(dy, dx) + np.pi/4) % (np.pi/2) - np.pi/4
        rotations = Rotation.from_euler("z", angles[:, None]).as_matrix()[:, :2, :2]
        local = rotations.transpose(0, 2, 1) @ hull
        angle = angles[np.argmin(np.ptp(local, axis=2).prod(axis=1))]
        return float(angle) if abs(angle) > np.deg2rad(.75) else 0.

    def poses(self, rgb, axis_only=False):
        red = rgb[..., 0]
        labels = paint_labels(rgb) if self.painted else None
        components, _ = ndimage.label(labels if self.painted else blue_mask(rgb))
        tiles = []
        for label, box in enumerate(ndimage.find_objects(components), 1):
            rows, cols = np.where(components[box] == label)
            if len(rows) < 300:
                continue
            swatch = None
            if self.painted:
                # Blending at a shadow edge can mimic a different paint color.
                values = labels[box][rows, cols]
                swatch = np.bincount(values).argmax()
                rows, cols = rows[values == swatch], cols[values == swatch]
                if len(rows) < 300:
                    continue
            xy = self.inverse @ np.array([cols + box[1].start + .5,
                                          rows + box[0].start + .5, np.ones(len(rows))])
            xy = xy[:2] / xy[2]
            yaw = 0. if axis_only else self._heading(xy)
            rotation = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
            local = rotation.T @ xy
            minimum = .023 if self.painted else .026
            if not np.all((np.ptp(local, axis=1) > minimum) & (np.ptp(local, axis=1) < .034)):
                continue
            center = rotation @ ((local.min(axis=1) + local.max(axis=1)) / 2)
            if self.painted:
                samples = FACE_GRID
            else:
                row, col = np.indices((7, 5)).reshape(2, -1)
                samples = PITCH * np.array([row-3, col-2])
            grid = rotation @ samples + center[:, None]
            count = grid.shape[1]
            points = np.vstack((grid, np.full(count, .030 if self.painted else .0304), np.ones(count)))
            uv = self.projection @ points
            u, v = np.floor(uv[:2] / uv[2]).astype(int)
            if np.any((u < 0) | (u >= red.shape[1]) | (v < 0) | (v >= red.shape[0])):
                continue
            if self.painted:
                errors = self.read_print(rgb, u, v)
            else:
                bits = (red[v, u] > 155).reshape(7, 5)
                errors = {letter: int(np.sum(bits != stencil(letter))) for letter in FONT}
            tiles.append((center, errors, yaw, swatch))
        tiles.sort(key=lambda tile: tile[0][1])
        self.swatches = [tile[3] for tile in tiles]
        return [tile[:3] for tile in tiles]


def decode(tiles, prompt):
    if prompt == INFER:
        candidates = WORDS
    else:
        match = re.fullmatch(r"Spell ([A-Z]{3,4})\.", prompt)
        if not match or len(set(match[1])) != len(match[1]) or not set(match[1]) <= FONT.keys():
            return None
        candidates = [match[1]]
    if not candidates or len(tiles) != (3 if prompt == INFER else 4):
        return None
    # Joint assignment prevents reusing a block. Reject ties and weak matches.
    scores = sorted((sum(tiles[i][1][letter] for i, letter in zip(order, word)), word, order)
                    for word in candidates for order in permutations(range(len(tiles)), len(word)))
    best, word, order = scores[0]
    if best > 4 or best == scores[1][0]:
        return None
    return word, order


class SpellPolicy(CameraStack):
    """Use Stack's guarded motion with a printed face tracker and tabletop goals."""

    # Stack's drift fit is specific to red-on-green contact. For a flat table,
    # compensate half the lateral deflection measured under load (seeds 0–7).
    release_drift = (0., 0., 0.)
    unloading_gain = .5
    orientation = "straighten"

    def __init__(self, urdf, low, high, intrinsics, extrinsics, wrist_intrinsics, blocks="classic"):
        super().__init__(urdf, low, high, intrinsics, extrinsics, wrist_intrinsics)
        self.reader = Reader(intrinsics, extrinsics, blocks)

    def _center(self, images, tip, pose):
        # Back-project both views onto the predicted printed face. The two
        # cameras often see opposite edges when the open jaws hide the center.
        wrist = self.wrist_intrinsics @ self.wrist_from_tip @ np.linalg.inv(tip)
        face = pose.copy()
        face[:3, 3] += (.015 if self.reader.painted else .0152) * face[:3, 2]
        points = []
        for name, projection in (("front", self.reader.projection), ("wrist", wrist)):
            rgb = images[name]
            mask = paint_labels(rgb) == self.swatch if self.reader.painted else blue_mask(rgb)
            if self.reader.painted:
                # Suppress thin false matches at blurred orange slot boundaries.
                mask = ndimage.binary_opening(mask, np.ones((3, 3), dtype=bool))
            rows, cols = np.where(mask)
            plane = (projection @ face)[:, [0, 1, 3]]
            rays = np.linalg.inv(plane) @ np.array([cols+.5, rows+.5, np.ones(len(rows))])
            visible = rays[2] > 0
            xy = rays[:2, visible] / rays[2, visible]
            # Ignore all other letters and any blue pixels beyond this footprint.
            points.append(xy[:, np.max(abs(xy), axis=0) < .021])
        samples = np.hstack(points)
        if samples.shape[1] < 50:
            return None
        lo, hi = samples.min(axis=1), samples.max(axis=1)
        delta = []
        for axis, (left, right) in enumerate(zip(lo, hi)):
            if right - left > .032:
                return None
            if right - left >= .028:
                delta.append((left + right) / 2)
            elif left < -.011 and right < .011:
                delta.append(left + .0149)
            elif right > .011 and left > -.011:
                delta.append(right - .0149)
            elif all(view.shape[1] >= 50 for view in points):
                # A jaw can hide just one corner of a rotated tile. Trust
                # only an edge independently located by both cameras.
                same_left = all(abs(view[axis].min() - left) < .0005 for view in points)
                same_right = all(abs(view[axis].max() - right) < .0005 for view in points)
                if same_left == same_right:
                    return None
                delta.append(left + .0149 if same_left else right - .0149)
            else:
                return None
        return face[:2, 3] + face[:2, :2] @ delta

    def _pickup_center(self, reading, prior, yaw=0., calibration_samples=None):
        tip = self._tip_transform(reading["state"]["right_arm"][:5])
        cube = np.eye(4)
        cube[:3, 3] = [*prior, CUBE_HALF]
        cube[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
        center = self._center(reading["image"], tip, cube)
        self.trace[-1]["descent_checks"] += 1
        return center

    def _read_held(self, reading, tip, offset):
        pose = tip @ offset
        center = self._center(reading["image"], tip, pose)
        if center is not None:
            pose[:2, 3] = center
            self.trace[-1]["held_fits"] += 1
        return pose

    def _place(self, observe, read_joints, offset, goal, yaw):
        # Keep the letter upright as we move above the slot. The cube rests
        # directly on the table, one cube height below the Stack release.
        joints = read_joints()
        tip = self._tip_transform(joints[:5]).astype(float)
        # Rotate the desired hand and cube together to keep their relative
        # transform fixed. The IK solver tracks the resulting hand attitude.
        reference = tip.copy()
        if self.orientation == "straighten" and yaw:
            reference[:3, :3] = Rotation.from_euler("z", -yaw).as_matrix() @ tip[:3, :3]
        carry, err = self._solve_held_position(reference, reference @ offset, [*goal, .067],
                                               joints[:5], preserve_rotation=True)
        if err > .005:
            self.stop = "carry_ik"
            return False
        # Synchronize pan and reach so the arm doesn't extend through earlier
        # letters while the slower shoulder is still rotating across the row.
        for q in np.linspace(joints[:5], carry, 33)[1:]:
            yield Waypoint("carry", np.r_[q, 0.], 1)
        yield Waypoint("carry", np.r_[carry, 0.], 10)
        reading = observe()
        joints = reading["state"]["right_arm"]
        if not self._has_grip(joints):
            self.stop = "lost_grip"
            return False
        tip = self._tip_transform(joints[:5]).astype(float)
        held = self._read_held(reading, tip, offset)
        offset = np.linalg.solve(tip, held)
        lower, err = self._solve_held_position(tip, held, [*goal, CUBE_HALF + .003],
                                               joints[:5], preserve_rotation=True)
        if err > .003:
            self.stop = "lower_ik"
            return False
        reference = self._tip_transform(lower).astype(float)
        angles, err = self._vertical_target(reference, .008, lower)
        if err > .001:
            self.stop = "align_ik"
            return False
        yield Waypoint("align_above", np.r_[angles, 0.], 23)
        loaded = self._tip_transform(read_joints()[:5])
        deflection = loaded[:2, 3] - self._tip_transform(angles)[:2, 3]
        aim = goal + self.unloading_gain * deflection
        aligned = yield from self._align_for_seat(observe, reference, angles, offset, aim, False)
        if aligned is None:
            self.stop = "alignment_failed"
            return False
        reference, angles, actual = aligned
        log = self.trace[-1]
        log["adjusted"] = self.last_alignment["applied"]
        log["offset_mm"] = self.last_alignment["offset"]
        if np.linalg.norm(log["offset_mm"]) > 12:
            self.stop = "outside_slot"
            return False

        # Stack detects support from extra vertical lag relative to free space.
        lag0 = actual[2, 3] - self._tip_transform(angles)[2, 3]
        for mm in range(7, -11, -1):
            angles, err = self._vertical_target(reference, mm / 1000, angles)
            if err > .001:
                self.stop = "seat_ik"
                return False
            yield Waypoint("seat", np.r_[angles, 0.], 3)
            q = read_joints()
            if not self._has_grip(q):
                self.stop = "lost_grip"
                return False
            lag = self._tip_transform(q[:5])[2, 3] - self._tip_transform(angles)[2, 3] - lag0
            if mm <= 4 and lag > .0007:
                log["support_lag_mm"] = float(lag*1000)
                break
        else:
            self.stop = "no_support"
            return False
        yield Waypoint("settle", np.r_[angles, 0.], self.settle_steps)
        if not self._has_grip(read_joints()):
            self.stop = "lost_grip"
            return False
        yield Waypoint("release", np.r_[angles, .65], 25)
        reference = self._tip_transform(angles).astype(float)
        for height in range(5, 41, 5):
            angles, err = self._vertical_target(reference, height / 1000, angles)
            if err > .003:
                self.stop = "withdraw_ik"
                return False
            yield Waypoint("lift_clear", np.r_[angles, .65], 3)
        return True

    def phases(self, image, prompt, observe, joints):
        self.trace = []
        poses = self.reader.poses(image, axis_only=self.orientation == "axis")
        tiles = [(xy, errors) for xy, errors, _ in poses]
        self.headings = [float(np.rad2deg(yaw)) for _, _, yaw in poses]
        result = decode(tiles, prompt)
        self.reading = "".join(min(errors, key=errors.get) for _, errors in tiles)
        self.plan_word = self.order = None
        self.stop = "unreadable"
        if result is None:
            return
        self.plan_word, self.order = result
        goals = FOUR_GOALS if len(self.plan_word) == 4 else GOALS
        for index, source in enumerate(self.order):
            self.trace.append(dict(letter=self.plan_word[index], descent_checks=0, held_fits=0))
            xy, _, yaw = poses[source]
            self.swatch = self.reader.swatches[source]
            pickup = yield from self._guarded_pickup(observe, xy, yaw)
            if pickup is None:
                self.stop = "pickup_guard"
                return
            seen, lift = pickup
            q = joints()
            if not self._has_grip(q):
                self.stop = "empty_grip"
                return
            offset = self._grasp_offset(seen, self._tip_transform(q[:5]).astype(float))
            offset[:3, :3] = offset[:3, :3] @ Rotation.from_euler("z", yaw).as_matrix()
            yield from lift
            q = joints()
            if not self._has_grip(q):
                self.stop = "lost_grip"
                return
            if not (yield from self._place(observe, joints, offset, goals[index], yaw)):
                return
        self.stop = "completed"
        yield Waypoint("park", PARK, 75)
