"""Fast planning tests with exact observations, plus independent physics scoring fixtures."""
from collections import Counter

import numpy as np
import sapien

from track1.spell import PARK
from . import BANK, SLOTS, TURN, XY, calculate, feasible
from .env import ArithmeticEnv, LAYOUTS, SUITES
from .planner import METHODS, Planner, arrange, blocker


def check_planning():
    assert calculate("74-3") == "71" and calculate("34-3") == "31"
    assert calculate("38+4") == "42" and calculate("2>8") == "0"
    assert calculate("3=3") == "1" and calculate("2×4") == calculate("16÷2") == "8"
    for invalid in ("", "1+2+3", "2÷0", "1÷2", "1>", "A"):
        try:
            calculate(invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    assert not feasible(["AA"], {"A": "4"})
    assert len(arrange({8: "1", 9: "7"}, "71")) == 3
    assert arrange({8: "7", TURN: "5"}, "75") == ((TURN, 9),)
    count = 0
    for suite in SUITES:
        for mapping in ("course", "shuffle"):
            env = ArithmeticEnv(suite, mapping)
            try:
                for seed in range(10):
                    obs, _ = env.reset(seed=seed)
                    assert env.observation_space.contains(obs)
                    for method in METHODS:
                        visible = {v["cell"]: k for k, v in env.start.items()}
                        actual = {i: [k, env.hidden[k]] for i, k in visible.items()}
                        agent = Planner(method, visible, env.hidden if method == "oracle" else None)
                        if method != "oracle":
                            assert not agent.memory
                        for word, answer in zip(env.words, env.answers, strict=True):
                            agent.begin(word)
                            if method == "memoryless":
                                assert not agent.memory
                            for _ in range(80):
                                action = agent.next_action()
                                if action is None:
                                    break
                                src, dst = action
                                assert dst not in actual
                                actual[dst] = actual.pop(src)
                                if dst == TURN:
                                    actual[dst].reverse()
                                agent.record(src, dst, actual[dst][0])
                                assert agent.memory.items() <= env.hidden.items()
                            else:
                                raise AssertionError("Planner loop")
                            assert agent.answer == answer
                            assert "".join(actual[i][0] for i in SLOTS if i in actual) == answer
                            count += 1
            finally:
                env.close()
    print(count, "logical questions checked")


def check_layouts():
    # Switching the inspection order must depend on geometry and observed
    # letters only. A previously read blocker should keep its association.
    positions = {0: XY[0], 1: XY[0] + [0., .050]}
    for method, expected in (("clearance", (1, TURN)), ("planned", (1, 1))):
        agent = Planner(method, {0: "H", 1: "U"})
        agent.begin("HUNT")
        assert agent.next_action(positions) == expected
        agent.record(1, TURN, "4")
        agent.record(TURN, 1, "4")
        assert agent.next_action(positions) == (1, 1)
        agent.record(1, 1, "4")
        assert agent.memory == {"U": "4"}
        assert agent.next_action({0: XY[0], 1: XY[1]}) == (0, TURN)
    for layout in LAYOUTS:
        env = ArithmeticEnv(layout=layout)
        try:
            env.reset(seed=0)
            start = env.start
            env.reset(seed=0)
            assert start == env.start
            cells = {v["cell"] for v in start.values()}
            assert len(cells) == len(BANK) and TURN not in cells
            assert cells.intersection(SLOTS) == (set(SLOTS) if layout in ("occupied", "crowded") else set())
            points = np.array([v["xy"] for v in start.values()])
            assert np.min(np.linalg.norm(points[:, None] - points, axis=2) + np.eye(len(BANK))) > .048
        finally:
            env.close()


def ideal_pairs(env, method):
    """Perfect sensing and placement. No physics, no measured time."""
    actual = {v["cell"]: [k, env.hidden[k]] for k, v in env.start.items()}
    positions = {v["cell"]: np.array(v["xy"]) for v in env.start.values()}
    agent = Planner(method, {i: item[0] for i, item in actual.items()})
    counts = Counter()
    for word, answer in zip(env.words, env.answers, strict=True):
        agent.begin(word)
        for _ in range(80):
            action = agent.next_action(positions)
            if action is None:
                break
            src, dst = action
            assert src == dst or dst not in actual
            if dst == TURN:
                assert blocker(src, positions) is None
                actual[src].reverse()
                counts["flips"] += 1
            else:
                counts["transfers"] += 1
                counts["reseats"] += int(src == dst)
            actual[dst] = actual.pop(src)
            positions.pop(src)
            positions[dst] = XY[dst]
            agent.record(src, dst, actual[dst][0])
            assert agent.memory.items() <= env.hidden.items()
        else:
            raise AssertionError("Rearrangement loop")
        assert "".join(actual[i][0] for i in SLOTS if i in actual) == answer
    return counts


def check_pairs():
    for mapping in ("course", "shuffle"):
        env = ArithmeticEnv(mapping=mapping, layout="pairs")
        totals = {m: Counter() for m in ("planned", "clearance")}
        comparisons = Counter()
        try:
            for seed in range(100):
                env.reset(seed=seed)
                cost = {}
                for method, total in totals.items():
                    counts = ideal_pairs(env, method)
                    total.update(counts)
                    # Fixed flip duration and nominal transfer cost in ticks.
                    cost[method] = 1048*counts["flips"] + 400*counts["transfers"]
                delta = cost["clearance"] - cost["planned"]
                comparisons["lower" if delta < 0 else "higher" if delta > 0 else "equal"] += 1
            print("Ideal pairs", mapping, totals, comparisons)
        finally:
            env.close()


def check_scorer():
    env = ArithmeticEnv()
    try:
        def setup(reverse=True):
            env.reset(seed=1)
            # Only the test fixture teleports objects. H and B supply 7 and 1.
            for k, cell in zip("HB", SLOTS, strict=True):
                actor, body = env.blocks[k]
                q = [0., 0., 1., 0.] if reverse else [1., 0., 0., 0.]
                actor.set_pose(sapien.Pose([*XY[cell], .015], q))
                body.set_linear_velocity(np.zeros(3))
                body.set_angular_velocity(np.zeros(3))

        setup(False)
        for _ in range(30):
            env.step(PARK)
        assert not env.submit()[1]
        setup()
        for _ in range(14):
            env.step(PARK)
        assert not env.submit()[1]
        setup()
        for _ in range(30):
            env.step(PARK)
        assert env.submit() == ("HINT", True)
        assert env.steps == 30 and env.streak == 0
        for _ in range(20):
            env.step(PARK)
        assert not env.submit()[1]
    finally:
        env.close()
    env = ArithmeticEnv(budget=2)
    try:
        env.reset(seed=0)
        assert not env.step(PARK)[3]
        assert env.step(PARK)[3]
    finally:
        env.close()
    print("Face, hold, prompt transition and timeout checks passed")


def check_session_planner():
    from .session_plan import HiddenDigit, SITES, SLOTS as slots, Top, arrange_digits

    def face(site, glyph, level=1):
        return Top(SITES[site], level, 0., glyph, 0, .01)

    left, right = slots
    board = {2: face(2, "1", 2)}
    assert arrange_digits(board, [8], "71") == (2, right)
    board = {left: face(left, "7"), right: face(right, "1"), 2: face(2, "5", 2)}
    assert arrange_digits(board, [], "71") is None
    assert arrange_digits(board, [8], "75") == (right, 8)
    assert arrange_digits(board, [8], "75", rebuild=True) == (left, 8)
    try:
        arrange_digits(board, [8], "77")
    except HiddenDigit:
        pass
    else:
        raise AssertionError("Repeated answer needs two copies")
    print("Stack, slot reuse and duplicate digit checks passed")


if __name__ == "__main__":
    check_planning()
    check_layouts()
    check_pairs()
    check_scorer()
    check_session_planner()
