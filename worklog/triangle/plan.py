"""Shared RGB-driven motion sequence for simulation and normalized V2."""
import numpy as np
from track1.arm_spec import HOME, SWAP_PARK
from worklog.triangle.feedback import next_stop, stroke


def plan(arms, origins, detect, measure, readings, *, recorded=True,
         offset=.026, gap=.014, h=.028, push_enabled=True, close_place=True,
         brace_enabled=True, limit=2, delta=(0., 0.)):
    u = np.tile(HOME, 2)

    def move(pose, grip, n, label):
        u[sl] = np.r_[pose, grip]
        return u.copy(), sl, n, label

    for side, c, d in [('left', 'red', 1), ('right', 'green', -1)]:
        sl = arms[side].slices[side]
        yield move(SWAP_PARK[sl][:5], 1.0, 25, 'clear')
    for side, c, d in [('left', 'red', 1), ('right', 'green', -1)]:
        arm = arms[side]
        sl = arm.slices[side]
        x, y = detect(c, d)
        axis = np.array([0.0, -d, 0.0])

        def ik(x, y, z):
            goal = np.array([x, y, z]) - origins[side] - axis * offset
            pose, err = arm._solve(goal, HOME[:5], 0, axis)
            if err > 0.004:
                raise RuntimeError('ik ' + str(err))
            return pose
        # Counter the typical +X slide of green during the final push.
        gx = .201 if recorded and brace_enabled and side == 'right' else .202
        gy = 0.179 + d * (0.001 if d == 1 else gap) + delta[0 if d == 1 else 1]
        yield move(ik(x, y, 0.074), 0.55, 60, 'above')
        yield move(ik(x, y, h), 0.55, 32, 'down')
        yield move(ik(x, y, h), 0.0, 28, 'close')
        yield move(ik(x, y, 0.075), 0.0, 30, 'lift')
        yield move(ik(gx, gy, 0.075), 0.0, 50, 'carry')
        z = h + (0.002 if d == 1 or push_enabled else 0.032)
        yield move(ik(gx, gy, z), 0.0, 40, 'lower')
        # Limit jaw travel near the stationary red prism.
        narrow = close_place and side == 'right'
        yield move(ik(gx, gy, z), 0.20 if narrow else 0.28, 20, 'release')
        yield move(ik(gx, gy, 0.075), 0.24 if narrow else 0.45, 30, 'up')
        if push_enabled and side == 'right':
            # Close above the table. Pinch along X so the side of the
            # fingers faces +Y. The waypoint height refers to the URDF tip.
            def push(y, z):
                pose, err = arm._solve([.202, y, z], HOME[:5], 0, np.array([1., 0., 0.]))
                if err > .002:
                    raise RuntimeError('push IK ' + str(err))
                return pose

            def brace(y, z):
                goal = np.array([.202, y, z]) - origins['left']
                pose, err = arms['left']._solve(goal, HOME[:5], 0, [0., 1., 0.])
                if err > .002:
                    raise RuntimeError('brace IK ' + str(err))
                u[:6] = np.r_[pose, 0.]

            start = .117 if close_place else .107
            yield move(push(start, .079), 0., 30, 'prepare')
            if brace_enabled:
                brace(.244, .079)
                yield move(push(start, .079), 0., 55, 'approach')
                brace(.244, .012)
            yield move(push(start, .012), 0., 28, 'behind')
            end = 158 if brace_enabled and not recorded else 162
            target = 224 if recorded else 218
            first = 118 if close_place else 108
            for y in np.linspace(first / 1000, end / 1000, (end - first) // 2 + 1):
                if brace_enabled:
                    brace(max(target / 1000, .244 - (y - .116)), .012)
                yield move(push(y, .012), 0., 3, 'push')
            if brace_enabled:
                for mm in range(1, 9):
                    brace((target + mm) / 1000, .012)
                    yield move(push(end / 1000 - mm / 1000, .012), 0., 3, 'soft')
            yield move(push(.112, .012), 0., 24, 'back')
            for iteration in range(limit + 1):
                readings.append(measure())
                end = next_stop(readings, end)
                if iteration == limit or end is None:
                    break
                for y, ticks in stroke(end):
                    yield move(push(y, .012), 0., ticks, 'nudge')
            if brace_enabled:
                for mm in range(target + 10, 245, 2):
                    brace(mm / 1000, .012)
                    yield move(push(.112, .012), 0., 3, 'unbrace')
                brace(.244, .079)
            yield move(push(.112, .079), 0., 24, 'clear_push')
            if brace_enabled:
                u[:6] = SWAP_PARK[:6]
        yield move(SWAP_PARK[sl][:5], 1.0, 65, 'park')
    yield move(SWAP_PARK[sl][:5], 1.0, 35, 'hold')
