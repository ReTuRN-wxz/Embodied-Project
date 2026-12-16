"""Offline adapter smoke test with synthetic targets and perfect joint tracking."""
from pathlib import Path
import os
import json
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from joint_units import degrees_to_normalized
from policy_adapter import PolicyFileAdapter
from triangle_v2_policy import PROMPT
from worklog.triangle.vision import TriangleView

root = Path('runs/triangle')
spans = {'left_arm': [2559,2369,2214,2273,4095], 'right_arm': [2558,2318,2227,2380,4095]}
scales = {s:np.r_[np.array(v)*360/4095/200, 1.] for s,v in spans.items()}
home = [[-4.34,-93.55,91.68,70.69,-2.18,14.37],[8.83,-87.42,89.96,70.31,3.60,22.48]]


def test(name, dx, dy):
    view = TriangleView(name)
    # Nearest inverse warp only for generating approximate raw test inputs.
    tree = cKDTree(view.rectify.coords.reshape(2,-1).T)
    indices = tree.query(np.indices((480,640)).reshape(2,-1).T)[1]
    def raw(path):
        frame = np.asarray(Image.open(path)).reshape(-1,3)[indices].reshape(480,640,3)
        return np.roll(frame, (dy, dx), axis=(0, 1))
    prefix = 'capture'+name
    start = raw(root/(prefix+'red.png'))
    green = raw(root/(prefix+'green.png'))
    final = raw(root/(prefix+'seam.png'))
    policy = PolicyFileAdapter(Path('triangle_v2_policy.py').resolve())
    policy.reset('sort', normalized=True)
    policy.set_normalized_scales(scales)
    state = {s:degrees_to_normalized(q, scales[s]) for s,q in zip(scales,home)}
    obs = dict(images={'front':start}, state=state, task=dict(prompt=PROMPT))
    p = policy.policy
    parks = 0
    previous = ''
    for tick in range(1350):
        target = policy.get_action(obs, strict=True)
        assert target.shape == (12,) and np.max(abs(target)) <= 100.001
        for s,row in zip(state,target.reshape(2,6)):
            assert np.max(abs(row[:5]-state[s][:5])*scales[s][:5]) < 2.89
            assert abs(row[5]-state[s][5]) < 1.501
            state[s] = row.copy()
        if p.phase != previous:
            if p.phase == 'park':
                parks += 1
                obs['images']['front'] = green
            if p.phase == 'back':
                obs['images']['front'] = final
            previous = p.phase
        if p.done:
            assert p.view.name == name and parks == 2 and p.readings
            print(name, dx, dy, tick, p.readings)
            return
    raise AssertionError('Timeout')


with TemporaryDirectory() as tmp:
    path = Path(tmp)/'fixture.json'
    path.write_text(json.dumps(dict(reset_deg_pct=home,
        jaw_pct=[[2,29,30,32,38,40],[20.5,32,33,34,40,46]])))
    os.environ['TRIANGLE_CALIBRATION'] = str(path)
    for name in ('sort','sort_late'):
        for dx, dy in ((0, 0), (-3, 3), (3, -3)):
            test(name, dx, dy)
