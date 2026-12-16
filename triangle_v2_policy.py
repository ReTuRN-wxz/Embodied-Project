"""Experimental normalized dual-arm triangle adapter. No device I/O."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from track1.arm_spec import TARGET_DELTA_LIMIT
from track1.stack_mount import stack_urdf
from track1.stack_v2 import ConsoleLocator, matrix
from track1.swap_v2 import LocalMotion
from worklog.triangle.plan import plan
from worklog.triangle.vision import TriangleView, refine_center

SIDES = ('left', 'right')
PROMPT = 'join the triangles along their longest edges'


@dataclass
class DummyPolicyConfig:
    policy_type: str = 'dual_arm'


class DummyPolicy:
    def __init__(self, config):
        if config.policy_type != 'dual_arm':
            raise ValueError('Both arms required')
        self.reset()

    def reset(self):
        self.normalized = self.done = self.fault = False
        self.scales = self.motion = None
        self.phase = 'ready'
        self.remaining = self.ticks = 0
        self.readings = []

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        if not self.normalized or self.motion is not None:
            raise RuntimeError('Reset in normalized mode first')
        values = np.stack([matrix(scales[s+'_arm'], (6,)) for s in SIDES])
        spans = values[:, :5] * (4095 * 200 / 360)
        if (np.any(values[:, 5] != 1) or np.any(spans < 1) or np.any(spans > 4095.001)
                or not np.allclose(spans, np.rint(spans), atol=.001)):
            raise ValueError('Invalid encoder spans')
        self.scales = values

    def frame(self):
        return self.view.align(self.view.rectify(self.rgb))

    def detect(self, color, d):
        loc = ConsoleLocator(self.view.k, self.view.ex)
        loc.corners = np.array([[x, y*d, z] for x, y in
                                [(-.0205, 0), (.0205, 0), (0, .020)] for z in (0., .03)])
        rgb = self.frame()
        xy = loc.locate(rgb, color, max_residual_px=4)
        if xy is None or not (.18 < xy[0] < .24 and .08 < d*(xy[1]-.179) < .145):
            raise ValueError('Missing triangle or unexpected starting placement')
        return refine_center(loc, rgb, color, xy)

    def start(self, measured):
        from joint_units import SINGLE_LIMITS_DEG
        self.view = TriangleView.raw(self.rgb)
        path = os.getenv('TRIANGLE_CALIBRATION')
        if not path:
            raise RuntimeError('Provide measured triangle jaw and reset values via TRIANGLE_CALIBRATION')
        cfg = json.loads(Path(path).read_text())
        self.jaws = matrix(cfg['jaw_pct'], (2, 6))
        if np.any(np.diff(self.jaws, axis=1) < 0) or self.jaws.min() < 0 or self.jaws.max() > 100:
            raise ValueError('Invalid jaw calibration')
        if np.max(abs(measured - matrix(cfg['reset_deg_pct'], (2, 6)))) > 5:
            raise ValueError('Unexpected dual-arm reset')
        self.command = measured.copy()
        limits = np.tile(SINGLE_LIMITS_DEG.astype(float), (2, 1, 1))
        span = 100*self.scales[:, :5]
        limits[:, :5, 0] = np.maximum(limits[:, :5, 0], -span)
        limits[:, :5, 1] = np.minimum(limits[:, :5, 1], span)
        self.limits = limits
        lo, hi = np.deg2rad(limits.reshape(12, 2)).T
        arms = {}
        for i, side in enumerate(SIDES):
            sl = slice(6*i, 6*i+6)
            # Wrist images are unused. LocalMotion requires a valid placeholder K.
            camera = dict(front_K=self.view.k, front_from_base=self.view.ex, wrist_K=self.view.k)
            arms[side] = LocalMotion(stack_urdf(), side, sl, camera, lo[sl], hi[sl])
        origins = {'left': np.array([0., .358, 0.]), 'right': np.zeros(3)}
        # Check the workspace before the first motion and again after clearing.
        self.detect('red', 1)
        self.detect('green', -1)
        self.motion = plan(arms, origins, self.detect, lambda: self.view.seam(self.frame()), self.readings)

    def get_action(self, inputs):
        if self.fault:
            raise RuntimeError('Reset after policy error')
        try:
            return self.update(inputs)
        except Exception:
            self.fault = True
            raise

    def update(self, inputs):
        from joint_units import normalized_to_degrees, degrees_to_normalized
        prompt = inputs['prompt'].strip().lower()
        transport = (prompt == 'sort the cubes by color' and
                     os.getenv('TRIANGLE_SORT_TRANSPORT') == '1')
        if self.scales is None or not (prompt == PROMPT or transport):
            raise ValueError('Expected normalized dual-arm triangle task')
        self.rgb = inputs['images']['front']
        if self.rgb.shape != (480, 640, 3) or self.rgb.dtype != np.uint8:
            raise ValueError('Expected raw front RGB')
        native = np.stack([matrix(inputs['state'][s+'_arm'], (6,)) for s in SIDES])
        if np.max(abs(native)) > 100 or native[:, 5].min() < -10:
            raise ValueError('Invalid joint feedback')
        if self.motion is None:
            self.start(np.stack([normalized_to_degrees(q, k) for q, k in zip(native, self.scales)]).astype(float))
        rate = np.r_[np.rad2deg(TARGET_DELTA_LIMIT[:5]), 1.5]
        if not self.remaining and not self.done:
            item = next(self.motion, None)
            if item is None:
                self.done = True
            else:
                target, sl, ticks, self.phase = item
                self.goal = np.rad2deg(target.reshape(2, 6).astype(float))
                for i, jaw in enumerate(target[5::6]):
                    self.goal[i, 5] = np.interp(jaw, [0., .20, .24, .28, .45, 1.], self.jaws[i])
                if np.any(self.goal < self.limits[:, :, 0]-.001) or np.any(self.goal > self.limits[:, :, 1]+.001):
                    raise ValueError('Out-of-range waypoint')
                self.remaining = max(ticks, int(np.ceil(np.max(abs(self.goal-self.command)/rate))))
        if not self.done:
            self.command += np.clip(self.goal-self.command, -rate, rate)
            self.remaining -= 1
            self.ticks += 1
        return np.concatenate([degrees_to_normalized(q, k) for q, k in zip(self.command, self.scales)])
