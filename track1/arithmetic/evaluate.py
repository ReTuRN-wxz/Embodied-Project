"""Matched physical SO-101 rollouts with a single clock across online questions."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from PIL import Image

from track1.front_policy import front_calibration, read_cameras
from track1.spell import PARK
from track1.scripted_lift import Waypoint
from . import BANK, TURN
from .env import ArithmeticEnv, LAYOUTS, SUITES
from .motion import Motion, MotionError
from .planner import METHODS, Planner


def episode(env, arm, method, seed, media=None, verbose=False):
    obs, _ = env.reset(seed=seed)
    arm.trace = []
    hz = env.config.physics_hz / env.config.substeps
    started = perf_counter()
    questions, events, frames = [], [], []
    stats = dict(grasps=0, flips=0, transfers=0, travel_m=0.)
    initial = env.render()
    if media:
        media.mkdir()
        Image.fromarray(initial).save(media / "start.png")
    agent = None

    def joints():
        return obs["state"]["right_arm"]

    def observe():
        return read_cameras(env, "front", "wrist")

    def execute(waypoints):
        nonlocal obs
        last = arm._tip_transform(joints()[:5])[:3, 3].copy()
        for w in waypoints:
            if w.phase == "close":
                stats["grasps"] += 1
            for _ in range(w.steps):
                obs, _, _, timeout, _ = env.step(w.target)
                current = arm._tip_transform(joints()[:5])[:3, 3].copy()
                stats["travel_m"] += float(np.linalg.norm(current - last))
                last = current
                if media and env.steps % 12 == 0:
                    frames.append(Image.fromarray(env.render()).resize((320, 240)))
                if timeout:
                    raise MotionError("timeout")
            if w.phase in ("close", "lift", "tilt") and not arm._has_grip(joints()):
                raise MotionError("lost_grip")

    status = "completed"
    try:
        faces = arm.reader.board(initial)
        if len(faces) != len(BANK) or TURN in faces:
            raise MotionError("Missing initial face")
        visible = {i: f.read(False) for i, f in faces.items()}
        agent = Planner(method, visible, env.hidden if method == "oracle" else None)
        word = obs["prompt"]
        while word:
            agent.begin(word)
            start = env.steps
            question = dict(word=word, start=start, known_before=len(agent.memory), success=False)
            questions.append(question)
            while True:
                positions = {i: f.xy for i, f in faces.items()}
                action = agent.next_action(positions)
                if action is None:
                    break
                src, dst = action
                flip = dst == TURN
                if src not in faces or (dst != src and dst in faces):
                    raise MotionError("Invalid move")
                event = dict(start=env.steps, src=src, dst=dst, before=agent.top[src])
                if src == dst:
                    event["reseat"] = True
                    if events and events[-1].get("reseat") and events[-1]["src"] == src:
                        raise MotionError("Reseat failed to clear neighbor")
                events.append(event)
                if verbose:
                    print(word, event, flush=True)
                if flip:
                    execute(arm.flip(faces[src]))
                    stats["flips"] += 1
                else:
                    execute(arm.transfer(faces[src], dst, observe, joints))
                    stats["transfers"] += 1
                faces = arm.reader.board(env.render())
                if set(faces) != (set(agent.top) - {src}) | {dst}:
                    raise MotionError("Unexpected board occupancy")
                reverse = agent.top[src].isalpha() if flip else not agent.top[src].isalpha()
                seen = faces[dst].read(reverse)
                agent.record(src, dst, seen)
                event.update(end=env.steps, observed=seen)
                for i, symbol in agent.top.items():
                    if faces[i].read(not symbol.isalpha()) != symbol:
                        raise MotionError("Unexpected change in another cell")
            # Each prompt requires a fresh stable answer, even for a repeated result.
            execute([Waypoint("submit", PARK, env.config.success_hold_steps)])
            word, ok = env.submit()
            question.update(expression=agent.expression, answer=agent.answer,
                            memory=agent.memory, success=ok, steps=env.steps-start,
                            elapsed_sim_s=(env.steps-start)/hz, cumulative=stats.copy())
            if media:
                Image.fromarray(env.render()).save(media / f"answer_{len(questions)}.png")
            if not ok:
                raise MotionError("incorrect_or_unstable")
    except (MotionError, ValueError) as exc:
        status = str(exc)
        if questions:
            questions[-1].setdefault("steps", env.steps - questions[-1]["start"])
            questions[-1].setdefault("elapsed_sim_s", questions[-1]["steps"]/hz)
            questions[-1].setdefault("cumulative", stats.copy())
            questions[-1].setdefault("memory", agent.memory)
    wall = perf_counter() - started
    if media:
        last = Image.fromarray(env.render())
        last.save(media / "final.png")
        if frames:
            frames[0].save(media / "sequence.gif", save_all=True, append_images=frames[1:],
                           duration=50, loop=0)
    return dict(seed=seed, method=method, status=status, correct=env.index,
                total=len(env.words), success=env.index == len(env.words),
                steps=env.steps, elapsed_sim_s=env.steps/hz, wall_s=wall,
                planning_s=agent.compute_s if agent else 0., initial_sha256=sha256(initial.tobytes()).hexdigest(),
                questions=questions, events=events, scoring_key=env.hidden, initial_layout=env.start, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["planned", "greedy"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--suite", choices=SUITES, default="words")
    parser.add_argument("--layout", choices=LAYOUTS, default="grid",
                        help="Grid, pose noise, occupied slots, both (crowded), or close pairs")
    parser.add_argument("--mapping", choices=("course", "shuffle"), default="course")
    parser.add_argument("--letters", help="Override the suite's eight uppercase letters")
    parser.add_argument("--words", nargs="+", help="Override prompt order, e.g. HINT HUNT TENT")
    parser.add_argument("--budget", type=int, default=48000, help="Total control ticks at 30 Hz")
    parser.add_argument("--blur", type=float, default=0.)
    parser.add_argument("--render", action="store_true", help="Record first method and seed at 8x speed")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.seeds) < 0 or any(len(set(x)) != len(x) for x in (args.seeds, args.methods)):
        parser.error("Use distinct methods and distinct nonnegative seeds")
    args.out.mkdir(parents=True)
    env = ArithmeticEnv(args.suite, args.mapping, args.budget, args.blur, letters=args.letters,
                        words=args.words, layout=args.layout, render_mode="rgb_array")
    try:
        arm = Motion(env.urdf, env.action_space.low, env.action_space.high, *front_calibration(env),
                     env.cameras["wrist"].get_intrinsic_matrix())
        rows = []
        report = dict(suite=args.suite, mapping=args.mapping, layout=env.layout, config=asdict(env.config),
                      methods=args.methods, seeds=args.seeds,
                      letters=env.letters, words=env.words, python=platform.python_version(),
                      versions={n: version(n) for n in ("sapien", "numpy", "scipy", "gymnasium", "Pillow")},
                      urdf_sha256=sha256(env.urdf.read_bytes()).hexdigest(), episodes=rows)
        for seed in args.seeds:
            for method in args.methods:
                media = args.out / "replay" if args.render and not rows else None
                row = episode(env, arm, method, seed, media, args.verbose)
                if rows and rows[-1]["seed"] == seed:
                    if (row["initial_sha256"] != rows[-1]["initial_sha256"]
                            or row["scoring_key"] != rows[-1]["scoring_key"]):
                        raise RuntimeError("Mismatched starting scene across methods")
                rows.append(row)
                print(seed, method, row["status"], row["correct"], "of", row["total"],
                      round(row["elapsed_sim_s"], 2), "s", row["flips"], "flips",
                      row["transfers"], "transfers", flush=True)
                (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for method in args.methods:
            subset = [r for r in rows if r["method"] == method]
            print(method, sum(r["success"] for r in subset), "/", len(subset), "sequences,",
                  sum(r["correct"] for r in subset), "/", sum(r["total"] for r in subset), "questions")
        common = {s for s in args.seeds if all(r["success"] for r in rows if r["seed"] == s)}
        if common:
            for method in args.methods:
                times = [r["elapsed_sim_s"] for r in rows if r["seed"] in common and r["method"] == method]
                print(method, "mean simulated seconds on", len(common), "matched completions",
                      round(float(np.mean(times)), 2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
