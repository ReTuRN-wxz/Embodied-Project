"""Local controller checks, without loading a renderer or connecting to an arm."""
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np

with patch.dict(sys.modules, {
    "sapien": SimpleNamespace(),
    "track1.lift": SimpleNamespace(CUBE_HALF=.015, HOME=np.zeros(6),
                                  TabletopEnv=object, load_so101=None),
    "track1.sort": SimpleNamespace(SORT_TARGETS={}),
}):
    import track1.front_policy as fp
    from track1.front_policy import CameraStack, FrontCubeLocator

p = object.__new__(CameraStack)
p._tip = lambda *_: np.eye(4)
p._tip_transform = lambda *_: np.eye(4)
p._vertical_target = lambda ref, height, q: (q, 0.)
p._solve = lambda xyz, seed, tilt, axis: (np.r_[xyz, axis[:2]], 0.)
for angle in (-.45, 0., .43):
    red = np.array([.22,.025])
    pickup, lift = p._plan_pickup(red, angle)
    assert len(pickup) == 3 and len(lift) == 8
    grasp = pickup[-1].target
    assert np.isclose(grasp[2], .028)
    axis = np.r_[np.cos(angle), np.sin(angle)]
    np.testing.assert_allclose(grasp[:2], red-.021*axis)
    np.testing.assert_allclose(grasp[3:5], axis)


def align(gap, shift):
    def read():
        return {"state": {"right_arm": np.r_[np.zeros(5), gap]}}
    red = np.eye(4)
    red[:2,3] = [.23+shift, 0.]
    p._read_held = lambda *_: red.copy()
    ref = np.eye(4)
    waypoints = list(p._align_for_seat(read, ref, np.zeros(5), np.eye(4), np.array([.23,0.]), False))
    return ref[:2,3], waypoints


delta, waypoints = align(.22, .002)
np.testing.assert_allclose(delta, [-.003094,.00025])
assert len(waypoints) == 1 and waypoints[0].phase == "align_above"
assert not align(.22, .001)[1]
assert not align(.22, .013)[1]
assert not align(.01, .005)[1]
print("Passed pickup heading, height, compensation, correction bounds and lost-grip checks")

k = np.array([[500.,0.,320.],[0.,500.,240.],[0.,0.,1.]])
ex = np.array([[1.,0.,0.,0.],[0.,-1.,0.,0.],[0.,0.,-1.,.515]])
factory = p.locator = FrontCubeLocator(k, ex)
prior = np.array([.2,0.])
assert not p._correct_front_center(prior, [prior])
assert not p._correct_front_center(prior, [prior, prior+.005])
assert not p._correct_front_center(prior, [prior+.010]*2)
assert not p._correct_front_center(prior, [prior+.0001]*2)
assert p.locator is factory
def episode(observe):
    assert p._correct_front_center(prior, [prior+[.004,0.]]*2)
    np.testing.assert_allclose(p.front_shift_px, [-4.,0.])
    assert p.locator.intrinsics[0,2] == 316.
    yield None
p._stack_phases = episode
steps = p.phases(None)
next(steps)
steps.close()
assert p.locator is factory and k[0,2] == 320.
print("Passed calibration bounds, sign, interrupted-episode reset and no input mutation")


def exercise_seat(supported, lose_at=None):
    """Drive the real phase generator with controlled joint tracking errors."""
    policy = object.__new__(CameraStack)
    goal = np.array([.23, 0.])
    policy.locator = SimpleNamespace(intrinsics=k, world_to_camera=ex,
        locate=lambda *a, **kw: goal.copy(), tabletop_red_center=lambda *a: goal.copy())
    policy.upper = np.ones(5)
    policy._solve_held_position = lambda *a, **kw: (np.zeros(5), 0.)
    policy._tip_transform = lambda q: np.eye(4)
    policy._vertical_target = lambda ref, h, q: (q, 0.)
    policy._read_held = lambda obs, tip, offset: tip @ offset

    def pickup(*args):
        yield from ()
        return goal, []
    policy._guarded_pickup = pickup
    phases = []

    def observe():
        phase = phases[-1].phase if phases else None
        gap = .01 if lose_at and phase == lose_at else .25
        return dict(state=dict(right_arm=np.r_[np.zeros(5),gap]), image=dict(front=None))

    def tip(q, origin):
        t = np.eye(4)
        if phases and phases[-1].phase == "seat" and supported:
            t[2,3] = .001
        return t
    policy._tip = tip
    with patch.object(fp, "fit_observed_cube", return_value=None):
        for action in policy.phases(observe):
            phases.append(action)
            if action.phase == "release":
                break
    return [(w.phase, w.steps) for w in phases]


assert exercise_seat(True)[-2:] == [("settle", 9), ("release", 25)]
unsupported = exercise_seat(False)
assert unsupported.count(("seat", 4)) == 18 and unsupported[-1][0] == "seat"
for event in ("carry", "align_above", "seat", "settle"):
    assert exercise_seat(True, event)[-1][0] == event
print("Passed support, no-support and aperture loss through the release decision")
