"""SO-101 motion and face reading. No simulator poses or hidden labels."""
from dataclasses import dataclass
from functools import lru_cache
from string import ascii_uppercase

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from track1.arm_spec import HOME
from track1.scripted_lift import Waypoint
from track1.spell import PARK
from track1.spell.paint import FACE_GRID, ink, paint_labels
from track1.spell.policy import Reader, SpellPolicy
from . import XY


class MotionError(RuntimeError):
    pass


def reach(arm, xy, yaw, support=0.):
    """Try the normal vertical pickup first, then a small outward tilt."""
    try:
        return list(arm.pinch(xy,yaw,support))
    except MotionError:
        pass
    axis = np.array([-np.sin(yaw),np.cos(yaw),0.])
    low = np.r_[xy,.028+support]-.021*axis
    for pitch in (5,10,15,20):
        q,err = arm._solve(low,HOME[:5],pitch,axis)
        if err > .003:
            continue
        high,err = arm._solve(low+[0,0,.05],q,pitch,axis)
        if err <= .008:
            return [Waypoint("approach",np.r_[high,.60],82),
                    Waypoint("descend",np.r_[q,.60],38),
                    Waypoint("close",np.r_[q,0.],28),
                    Waypoint("lift",np.r_[high,0.],36)]
    raise MotionError("No reachable approach")


@dataclass
class Face:
    xy: np.ndarray
    yaw: float
    swatch: int
    costs: dict

    def read(self, reverse):
        allowed = "0123456789+-×÷>=" if reverse else ascii_uppercase
        symbol = min(allowed, key=self.costs.get)
        if self.costs[symbol] > .35:
            raise MotionError(f"Low confidence reading at {self.xy}")
        return symbol


def normalize(x):
    x = x - x.mean()
    return x / max(np.linalg.norm(x), 1e-8)


@lru_cache(None)
def templates():
    coords = (FACE_GRID/.030 + .5) * 256 - .5
    return {k: normalize(ndimage.map_coordinates(ink(k), coords, order=1))
            for k in ascii_uppercase + "0123456789+-×÷>="}


class BoardReader(Reader):
    @staticmethod
    def read_print(rgb, u, v):
        light = normalize(rgb[v, u].min(axis=1).astype(float))
        return {k: float(1 - t @ light) for k, t in templates().items()}

    def board(self, rgb):
        faces = {}
        for i, (xy, costs, yaw) in enumerate(self.poses(rgb)):
            distances = np.linalg.norm(XY - xy, axis=1)
            address = int(distances.argmin())
            if address in faces or distances[address] > .019:
                raise MotionError("Block displaced outside its cell")
            faces[address] = Face(xy, yaw, self.swatches[i], costs)
        return faces


class Motion(SpellPolicy):
    def __init__(self, urdf, low, high, k, ext, wrist):
        super().__init__(urdf, low, high, k, ext, wrist, "course")
        self.reader = BoardReader(k, ext, "course")
        self.trace = []

    def _pickup_center(self, reading, prior, yaw=0., calibration_samples=None):
        seen = super()._pickup_center(reading, prior, yaw, calibration_samples)
        if seen is not None:
            return seen
        # At the far edge of the board the arm can hide most of the top
        # face. Check two perpendicular edges directly in wrist RGB.
        tip = self._tip_transform(reading["state"]["right_arm"][:5])
        projection = self.wrist_intrinsics @ self.wrist_from_tip @ np.linalg.inv(tip)
        mask = paint_labels(reading["image"]["wrist"]) == self.swatch
        rotation = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
        center = []
        for axis in range(2):
            estimates = []
            for sign in (-1, 1):
                edge, tangent = np.meshgrid(np.linspace(.012, .018, 31), np.linspace(-.012, .012, 25))
                local = np.stack([edge.ravel()*sign, tangent.ravel()])
                if axis == 1:
                    local = local[::-1]
                xy = rotation @ local + prior[:, None]
                rays = projection @ np.vstack([xy, np.full(edge.size, .03), np.ones(edge.size)])
                u, v = np.floor(rays[:2]/rays[2]).astype(int)
                valid = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
                sampled = np.zeros(edge.size, dtype=bool)
                sampled[valid] = mask[v[valid], u[valid]]
                rows = sampled.reshape(edge.shape)
                good = valid.reshape(edge.shape).all(axis=1) & rows[:, 0] & ~rows[:, -1]
                if good.sum() >= 10:
                    widths = edge[0, np.argmax(~rows[good], axis=1)] - .0001
                    if np.std(widths) < .0006:
                        estimates.append(sign*(np.median(widths)-.015))
            if not estimates or np.ptp(estimates) > .001:
                return None
            center.append(np.mean(estimates))
        return prior + rotation @ center

    def pinch(self, xy, yaw=0., support=0.):
        axis = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        target = np.r_[xy, .028 + support] - .021 * axis
        high, err = self._solve(target + [0., 0., .07], HOME[:5], 0, axis)
        low, err_low = self._solve(target, high, 0, axis)
        if err > .014 or err_low > .003:
            raise MotionError("Unreachable turn grasp")
        yield Waypoint("approach", np.r_[high, .60], 82)
        yield Waypoint("descend", np.r_[low, .60], 38)
        yield Waypoint("close", np.r_[low, 0.], 28)
        yield Waypoint("lift", np.r_[high, 0.], 36)
        return high

    def quarter(self, xy):
        # Pinch along y, move outward, tilt about y, open near the table.
        # Contact and gravity complete the quarter-turn. The same maneuver
        # on the newly exposed blank face brings the reverse side up.
        high = yield from self.pinch(xy)
        axis = np.array([0., 1., 0.])
        q = high
        for x, angle in ((.23, 25), (.279, 50), (.30, 68)):
            q, err = self._solve([x, 0., .10], q, angle, axis)
            if err > .01:
                raise MotionError("Unreachable tilt")
            yield Waypoint("tilt", np.r_[q, 0.], 32)
        drop, err = self._solve([.30, 0., .031], q, 68, axis)
        if err > .004:
            raise MotionError("Unreachable turn release")
        yield Waypoint("lower", np.r_[drop, 0.], 36)
        yield Waypoint("release", np.r_[drop, .64], 28)
        yield Waypoint("withdraw", np.r_[q, .64], 48)
        yield Waypoint("return", np.r_[high, .64], 52)
        yield Waypoint("park", PARK, 80)

    def flip(self, face):
        yield from self.quarter(face.xy)
        # Blank side has no readable glyph. Regrasp at the calibrated landing
        # point, then require a new RGB reading before committing any memory.
        yield from self.quarter([.304, .018])

    def transfer(self, face, dest, observe, joints):
        self.trace.append(dict(descent_checks=0, held_fits=0))
        self.swatch = face.swatch
        pickup = yield from self._guarded_pickup(observe, face.xy, face.yaw)
        if pickup is None:
            raise MotionError("pickup_guard")
        seen, lift = pickup
        q = joints()
        if not self._has_grip(q):
            raise MotionError("empty_grip")
        offset = self._grasp_offset(seen, self._tip_transform(q[:5]).astype(float))
        offset[:3, :3] = offset[:3, :3] @ Rotation.from_euler("z", face.yaw).as_matrix()
        yield from lift
        if not self._has_grip(joints()):
            raise MotionError("lost_grip")
        placed = yield from self._place(observe, joints, offset, XY[dest], face.yaw)
        if not placed:
            raise MotionError(self.stop)
        yield Waypoint("park", PARK, 80)
