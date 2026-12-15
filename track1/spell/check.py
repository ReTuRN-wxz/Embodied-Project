"""Negative scoring checks and a one-bit OCR stress test on rendered boards."""
from collections import Counter
from itertools import chain

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from . import ANAGRAMS, FONT, GOALS, INFER, PAIRS, PARK, TRANSFER, WORDS, stencil
from .env import SpellConfig, SpellEnv
from .policy import Reader, decode


def check_scoring():
    assert len(set("".join(sorted(w)) for w in WORDS)) == len(WORDS)
    assert not set(WORDS).intersection(chain.from_iterable(TRANSFER))
    for a, b in PAIRS + TRANSFER:
        assert len(set(a)) == len(set(b)) == 3 and len(set(a+b)) == 4
        assert set(a+b) <= FONT.keys()
    # C A ? leaves CAR and CAT tied. A controller must not guess the missing letter.
    incomplete = [(None, {k: int(np.sum(stencil(k) != stencil(letter))) for k in FONT})
                  for letter in "CA"]
    incomplete.append((None, dict.fromkeys(FONT, 0)))
    assert decode(incomplete, INFER) is None
    env = SpellEnv("prompt")
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs) and obs["prompt"] == "Spell CAT."

        def fixture(order="CAT", rotation=0., distractor=0., parked=True):
            for k, pos in zip(order + "R", [*GOALS, env.start["R"] + [0., distractor]], strict=True):
                actor, body = env.blocks[k]
                env._reset_cube(actor, body, pos)
                if k == "C":
                    q = Rotation.from_euler("z", rotation, degrees=True).as_quat(scalar_first=True)
                    actor.set_pose(sapien.Pose(actor.pose.p, q))
            env._held_steps = 0
            env._done = False
            target = PARK.copy()
            if not parked:
                target[0] -= .3
                env.robot.set_qpos(target)
            for i in range(15):
                _, _, done, _, info = env.step(target)
                if i < 14:
                    assert not done
            return info["success"]

        assert fixture()
        assert not fixture(order="ACT")
        assert not fixture(rotation=90.)
        assert not fixture(distractor=.02)
        assert not fixture(parked=False)
    finally:
        env.close()


def independent(tiles, prompt):
    # Accept a block only if its own closest letter is unique.
    text = ""
    for _, errors in tiles:
        matches = [k for k, v in errors.items() if v == min(errors.values())]
        if len(matches) != 1:
            return None
        text += matches[0]
    words = WORDS if prompt == INFER else [prompt[6:-1]]
    for word in words:
        if all(text.count(k) == 1 for k in word):
            return word, tuple(text.index(k) for k in word)
    return None


def stress(mode):
    env = SpellEnv(mode, render_mode="rgb_array")
    counts = Counter()
    try:
        camera = env.cameras["front"]
        reader = Reader(camera.get_intrinsic_matrix(), camera.get_extrinsic_matrix())
        for seed in range(1000, 1032):
            obs, _ = env.reset(seed=seed)
            prompt = obs["prompt"]
            tiles = reader.detect(env.render())
            source = sorted(env.start, key=lambda k: env.start[k][1])
            truth = env.word, tuple(source.index(k) for k in env.word)
            assert decode(tiles, prompt) == independent(tiles, prompt) == truth
            assert decode(tiles, "Spell ZZZ.") is None
            for i, letter in enumerate(source):
                assert tiles[i][1][letter] == 0
                for bit in range(35):
                    # Exhaust every single flipped sample in the clean 5x7 stencils.
                    errors = {k: cost + (1 if stencil(k).flat[bit] == stencil(letter).flat[bit] else -1)
                              for k, cost in tiles[i][1].items()}
                    noisy = tiles.copy()
                    noisy[i] = (tiles[i][0], errors)
                    counts["cases"] += 1
                    for method in independent, decode:
                        answer = method(noisy, prompt)
                        label = "correct" if answer == truth else "abstain" if answer is None else "wrong"
                        counts[f"{method.__name__}_{label}"] += 1
    finally:
        env.close()
    print(mode, dict(counts), flush=True)


def check_motion():
    """Disturb the first target after the initial image, then verify RGB replanning."""
    from track1.front_policy import front_calibration, read_cameras
    from .policy import SpellPolicy

    env = SpellEnv("prompt", render_mode="rgb_array")
    try:
        policy = SpellPolicy(env.urdf, env.action_space.low, env.action_space.high,
                             *front_calibration(env), env.cameras["wrist"].get_intrinsic_matrix())
        for test in ("shift", "blank"):
            obs, _ = env.reset(seed=0)
            initial = env.render()
            if test == "shift":
                # Test fixture only. No pose, identity or shift is sent to the controller.
                actor, body = env.blocks["C"]
                env._reset_cube(actor, body, env.start["C"] + [.003, 0.])

            def observe():
                reading = read_cameras(env, "front", "wrist")
                if test == "blank":
                    for image in reading["image"].values():
                        image.fill(0)
                return reading

            phases = []
            done = False
            for w in policy.phases(initial, obs["prompt"], observe, lambda: obs["state"]["right_arm"]):
                phases.append(w.phase)
                for _ in range(w.steps):
                    obs, _, done, truncated, _ = env.step(w.target)
                    if done or truncated:
                        break
                if done or truncated:
                    break
            print(test, policy.stop, env.steps, "clearances", phases.count("pickup_clear"))
            if test == "shift":
                assert phases.count("pickup_clear") == 1 and done
            else:
                assert policy.stop == "pickup_guard" and "close" not in phases
    finally:
        env.close()


def check_rotations():
    for first, second in ANAGRAMS:
        assert first != second and sorted(first) == sorted(second)
        assert len(set(first)) == 4 and set(first) <= FONT.keys()
    env = SpellEnv("anagram", SpellConfig(max_steps=1400, scatter=True, yaw_deg=35),
                   render_mode="rgb_array")
    try:
        camera = env.cameras["front"]
        reader = Reader(camera.get_intrinsic_matrix(), camera.get_extrinsic_matrix())
        for seed in range(16):
            obs, _ = env.reset(seed=seed)
            rgb = env.render()
            if seed % 2:
                assert np.array_equal(rgb, previous) and obs["prompt"] != previous_prompt
            previous, previous_prompt = rgb, obs["prompt"]
            poses = reader.poses(rgb)
            source = sorted(env.start, key=lambda k: env.start[k][1])
            for (center, errors, angle), k in zip(poses, source, strict=True):
                assert np.linalg.norm(center - env.start[k]) < .001
                assert abs(np.rad2deg(angle) - env.start_yaw[k]) < 1.5
                assert errors[k] == 0
            tiles = [(xy, errors) for xy, errors, _ in poses]
            assert decode(tiles, obs["prompt"]) == (env.word, tuple(source.index(k) for k in env.word))
            assert decode(tiles, "Spell POOL.") is None
    finally:
        env.close()


if __name__ == "__main__":
    check_scoring()
    check_rotations()
    check_motion()
    for mode in ("infer", "prompt", "transfer"):
        stress(mode)
