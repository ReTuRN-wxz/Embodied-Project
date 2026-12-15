"""Run a continuous, scored drop-to-answers episode in the dual-arm simulator."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .motion import MotionError
from .session_env import Session
from .session_policy import Controller
from .explore import Explorer
from .active import Active
from .fusion import Fusion
from .adaptive import Adaptive
from .clearing import Selective
from .tracked import Tracked
from .retrieval import Retrieval
from .persistent import Persistent
from .access import Access
from .border import Border
from .sweep import Sweep
from .tempo import Reserve, Tempo
from .parallax import Parallax
from .catalogue import Catalogue
from .oriented import Oriented
from .digit_policy import Digits, Inventory
from .registered import Registered
from .retry import Retry
from .compact import Compact
from .recheck import Recheck
from .flow import Flow, Parked, Swift, Rescue

SEARCH = {"active":Active, "fusion":Fusion, "adaptive":Adaptive, "selective":Selective,
          "explore":Explorer, "coverage":Explorer, "tracked":Tracked, "retrieval":Retrieval,
          "persistent":Persistent, "access":Access, "border":Border, "sweep":Sweep,
          "reserve":Reserve,"tempo":Tempo,"parallax":Parallax,"catalogue":Catalogue,
          "oriented":Oriented, "digits":Digits, "inventory":Inventory, "fresh":Digits,
          "registered":Registered, "retry":Retry, "compact":Compact,
          "recheck":Recheck, "flow":Flow, "swift":Swift, "rescue":Rescue, "parked":Parked}
DIGITAL = {name for name,policy in SEARCH.items() if issubclass(policy,Active)}


def run(env, seed, layout, method, media=None, *, probes=8, audit=False, ordering="cost"):
    events, questions = [], []
    truth = []
    started = perf_counter()
    movie = None
    hz = env.config.physics_hz / env.config.substeps

    def tick(target):
        obs, _, _, timeout, _ = env.step(target)
        if timeout:
            raise MotionError("Timeout")
        return obs["state"]["arm"]

    def event(action, **details):
        events.append(dict(tick=env.steps, action=action, **details))
        if audit and action in {"probe","nudge","uncover","failed","accepted"}:
            # Evaluator-only snapshots. Do not attach data to policy objects or
            # modify the event payload that the controller passed in.
            truth.append(dict(event=len(events)-1,
                              xyz_mm={k:np.rint(a.pose.p*1000).astype(int).tolist()
                                      for k,(a,_) in env.blocks.items()},
                              normals={k:a.pose.to_transformation_matrix()[:3,2].round(3).tolist()
                                       for k,(a,_) in env.blocks.items()}))
        if movie:
            movie.update(env, action, policy, details)

    factory = SEARCH.get(method, Controller)
    if method in DIGITAL-{"active"} and not env.digital:
        raise ValueError("This method requires digital output")
    if method == "active" and not env.digital:
        from .turning import PhysicalActive
        factory = PhysicalActive
    options = dict(probes=probes) if issubclass(factory, Explorer) else {}
    env.digit_task = issubclass(factory,Digits)
    if env.digit_task and any(len(w)!=4 or len(a)!=4 or not a.isdecimal()
                              or any(not env.hidden[k].isdigit() for k in w)
                              for w,a in zip(env.words,env.answers,strict=True)):
        raise ValueError("Digit sessions require four letters mapping to a four-digit number")

    def new_policy():
        agent = factory(env.controller(),env.cameras["front"].get_intrinsic_matrix(),
                        env.home_action,tick,env.render_cameras,event,method,**options)
        agent.digital = env.digital
        agent.ordering = ordering
        return agent

    if ordering not in ("cost","risk","gain") or (method not in DIGITAL and ordering!="cost"):
        raise ValueError("Ordering ablations require an active policy")
    policy = new_policy()
    if media:
        from .session_video import Replay
        media.mkdir()
        movie = Replay(media)
        env.recorder_hook = movie.capture
    status = "completed"
    try:
        scene = env.start(seed, layout)
        initial = env.render()
        if media:
            Image.fromarray(initial).save(media/"start.png")
        if not scene["settled"] or scene["fallen"]:
            raise MotionError("Unstable start")
        if not isinstance(policy, Active):
            policy.scan()
        while env.prompt:
            if method=="fresh" and questions:
                prior = policy
                policy = new_policy()
                policy.inspections,policy.moves = prior.inspections,prior.moves
                event("forget")
            question = dict(word=env.prompt, start=env.steps, success=False)
            questions.append(question)
            policy.solve(env.prompt)
            if env.digital:
                _, ok = env.submit_digital(policy.expression, policy.answer, policy.memory)
            else:
                env.checking = True
                policy.move(env.home_action, env.config.success_hold_steps)
                env.checking = False
                _, ok = env.submit()
            question.update(expression=policy.expression, answer=policy.answer,
                            success=ok, ticks=env.steps-question["start"],
                            memory=policy.memory.copy(), inspections=policy.inspections,
                            transfers=policy.moves)
            event("accepted" if ok else "rejected", answer=policy.answer)
            if media:
                Image.fromarray(env.render()).save(media/f"answer_{len(questions)}.png")
            if not ok:
                raise MotionError("Rejected digital answer" if env.digital else "Rejected physical answer")
    except (ValueError, MotionError) as exc:
        status = str(exc)
        event("failed", error=status)
        if questions:
            questions[-1].update(memory=policy.memory.copy(), ticks=env.steps-questions[-1]["start"])
    finally:
        env.recorder_hook = None
        if movie:
            movie.close()
    return dict(seed=seed, layout=layout, method=method, status=status,
                task="digits" if env.digit_task else "arithmetic",
                ordering=ordering if method in DIGITAL else "legacy",
                output="digital" if env.digital else "physical",
                success=env.index == len(env.words), correct=env.index, total=len(env.words),
                ticks=env.steps, elapsed_sim_s=env.steps/hz, wall_s=perf_counter()-started,
                initial_sha256=sha256(initial.tobytes()).hexdigest(),
                settled_ticks=scene["ticks"], raised=scene["raised"], side_or_tilt=scene["side_or_tilt"],
                fallen_end=sum(int(a.pose.p[2]<0) for a,_ in env.blocks.values()),
                evaluator=truth,
                inspections=policy.inspections, transfers=policy.moves, events=events, questions=questions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", choices=("edge","side","loose"), default="edge")
    parser.add_argument("--words", nargs="+", default=["HUNT","HINT","TENT"])
    parser.add_argument("--schedule",type=Path,help="Four-digit prompt CSV keyed by scene seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--method", choices=("planned","rebuild","forget",*SEARCH),
                        default="planned")
    parser.add_argument("--render", action="store_true", help="Record the first attempt as MP4")
    parser.add_argument("--audit", action="store_true", help="Save simulator truth for offline diagnostics")
    parser.add_argument("--ordering", choices=("cost","risk","gain"), default="cost")
    parser.add_argument("--output", choices=("digital","physical"),
                        help="Default digital for active, physical for legacy methods")
    parser.add_argument("--probes", type=int, help="Maximum search picks per question (8)")
    args = parser.parse_args()
    search = args.method in SEARCH
    if args.probes is not None and (args.probes < 1 or not search):
        parser.error("--probes requires a search method and a positive limit")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Expected distinct nonnegative seeds")
    schedule = None
    if args.schedule:
        from .digit_schedule import load
        schedule = load(args.schedule)
        if not issubclass(SEARCH.get(args.method,Controller),Digits) or not set(args.seeds)<=schedule.keys():
            parser.error("Use a digit policy and seeds in the schedule")
    args.out.mkdir(parents=True)
    episodes = []
    report = dict(versions={k:version(k) for k in ("sapien","opencv-python","Pillow","numpy","scipy")},
                  words=None if schedule else args.words, episodes=episodes,
                  probes=(args.probes or 8) if search else None)
    digital = args.output == "digital" if args.output else args.method in DIGITAL
    for seed in args.seeds:
        words = schedule[seed] if schedule else args.words
        env = Session(words, digital=digital)
        try:
            row = run(env, seed, args.layout, args.method,
                      args.out/"replay" if args.render and not episodes else None,
                      probes=args.probes or 8, audit=args.audit, ordering=args.ordering)
        finally:
            env.close()
        row["words"] = words
        episodes.append(row)
        print(seed, args.method, row["correct"], "/", row["total"], row["status"],
              round(row["elapsed_sim_s"],2), "s", flush=True)
        (args.out/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        if "ErrorDeviceLost" not in str(error):
            raise
        # Some Vulkan workers hang during interpreter teardown after a
        # device loss. All completed episodes have already been persisted.
        # Only the standalone simulation process exits here. A batch parent
        # checks the traceback and restarts from the first incomplete seed.
        import os
        import sys
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)
