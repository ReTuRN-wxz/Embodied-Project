"""Offline exercise of the course file loader with SAPIEN feedback. No device I/O."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOME_DEG = np.array([[-4.34, -93.55, 91.68, 70.69, -2.18, 14.37],
                     [8.83, -87.42, 89.96, 70.31, 3.60, 22.48]])
SIDES = ("left", "right")


def load_adapter(archive):
    with zipfile.ZipFile(archive) as z:
        member, = [name for name in z.namelist() if name.endswith("scripts/policy_adapter.py")
                   and "__MACOSX" not in name]
        sys.path.insert(0, str(archive.resolve())+"/"+member.rsplit("/", 1)[0])
    from policy_adapter import PolicyFileAdapter
    return PolicyFileAdapter(ROOT/"swap_v2_policy.py")


def fixture(env, jaws, directory):
    from track1.front_policy import front_calibration
    k, ex = front_calibration(env)
    for profile in jaws.values():
        profile["park"] = max(profile["approach"], profile["release"]) + 4
    cfg = dict(fixture_only=True, reset_deg_pct=HOME_DEG.tolist(),
               front_K=k.tolist(), front_from_table=ex.tolist(),
               origins_m={s:env.arm_origins[s].tolist() for s in SIDES}, heading_rad=[0.,0.],
               wrists={s:dict(wrist_K=env.cameras[s+"_wrist"].get_intrinsic_matrix().tolist())
                       for s in SIDES}, jaws=jaws, buffer_xy_m=[.22,.303], allow_sort_transport=True)
    path = directory/"synthetic-only.json"
    path.write_text(json.dumps(cfg, indent=2))
    os.environ["SWAP_OFFLINE_FIXTURE"] = "1"
    os.environ["SWAP_CALIBRATION"] = str(path)
    os.environ["SWAP_LOG_DIR"] = str(directory)


def test_episode(adapter, env, seed, jaws, normalized=False):
    from track1.swap_trials import Stress
    env.configure(Stress())
    env.reset(seed=seed)
    if normalized:
        adapter.reset("sort", normalized=True)
        from joint_units import normalized_to_degrees, degrees_to_normalized
        scale = np.r_[np.array([2558, 2318, 2227, 2380, 4095]) * (360/4095/200), 1.]
        adapter.set_normalized_scales({s+"_arm":scale for s in SIDES})
    else:
        adapter.reset("sort")
    p = adapter.policy
    q = np.deg2rad(HOME_DEG)
    q[:,5] = .02
    last = HOME_DEG.copy()
    for side, row in zip(SIDES, q, strict=True):
        env.robots[side].set_qpos(row)
        env.robots[side].set_qvel(np.zeros(6))
    env._targets = q.ravel().astype(np.float32)
    env._set_targets(env._targets)
    times = []
    images = env.render_cameras()
    for tick in range(1900):
        if not p.remaining:
            images = env.render_cameras()
        state = {}
        for i, s in enumerate(SIDES):
            measured = env.robots[s].get_qpos()
            width = measured[5]
            row = np.rad2deg(measured)
            # Synthetic sensor conversion for offline tests only.
            row[5] = np.interp(width, [.02,.21,.30,.60,1.],
                               [HOME_DEG[i,5],jaws[s]["width"],jaws[s]["width"],jaws[s]["approach"],jaws[s]["park"]])
            state[s+"_arm"] = degrees_to_normalized(row, scale) if normalized else row
        inputs = dict(state=state, task=dict(prompt="sort the cubes by color"), images=images)
        before = time.perf_counter()
        cmd = adapter.get_action(inputs).reshape(2,6)
        times.append(time.perf_counter()-before)
        if normalized:
            cmd = np.array([normalized_to_degrees(row, scale) for row in cmd])
        assert np.isfinite(cmd).all() and cmd.shape == (2,6)
        changed = np.max(abs(cmd-last), axis=1) > .001
        assert sum(changed) <= 1, "Both arms changed command"
        last = cmd.copy()
        target = np.deg2rad(cmd)
        for i, s in enumerate(SIDES):
            j = jaws[s]
            # Map the calibrated setpoints to the simulation jaw drives.
            target[i,5] = np.interp(cmd[i,5], [j["close"],j["approach"],j["park"]], [0,.60,1.])
        _, _, done, timeout, info = env.step(target.ravel())
        if done or timeout or info["contact_seen"] or p.finished:
            break
    return dict(seed=seed, success=done, steps=env.steps, phase=p.phase, contact=info["contact_seen"],
                status=p.controller.status, timing_s=sum(max(t,1/30) for t in times),
                max_policy_ms=1000*max(times), error_mm={c:1000*v["error_m"] for c,v in info["cubes"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("track1_robot_console.zip"))
    parser.add_argument("--jaws", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--normalized", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[100])
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    print("Console SHA256", hashlib.sha256(args.zip.read_bytes()).hexdigest(), flush=True)
    adapter = load_adapter(args.zip)
    adapter.reset("sort")
    assert "sapien" not in sys.modules
    from track1.swap_trials import TrialEnv
    env = TrialEnv(render_mode="rgb_array")
    jaws = json.loads(args.jaws.read_text())
    fixture(env, jaws, args.out)
    rows = []
    for seed in args.seeds:
        row = test_episode(adapter, env, seed, jaws, args.normalized)
        print(row, flush=True)
        rows.append(row)
    (args.out/"results.json").write_text(json.dumps(rows, indent=2))
    for path in args.out.glob("swap-*.jsonl"):
        logs = [json.loads(line) for line in path.read_text().splitlines()]
        assert all(r["tick"] == i+1 for i,r in enumerate(logs))
        for row in logs:
            if "frame_prefix" in row:
                assert len(list(path.parent.glob(row["frame_prefix"]+"-*.jpg"))) == 3
    if not all(row["success"] for row in rows):
        raise SystemExit("Offline checks include unsuccessful swaps")


if __name__ == "__main__":
    main()
