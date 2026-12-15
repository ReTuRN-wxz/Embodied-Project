"""Online decisions over observed faces only. No simulator, mapping table or future prompts."""
from collections import Counter
from heapq import heappop, heappush
from time import perf_counter

import numpy as np

from . import BANK, SLOTS, TURN, XY, calculate


METHODS = ("memoryless", "exhaustive", "lazy", "greedy", "planned", "clearance", "oracle")
# Calibrated for the positive-y moving jaw in Motion.quarter, in metres.
PINCH_GAP = .059


def blocker(src, positions):
    """Neighbor in the swept area of the moving jaw during a y-axis pinch."""
    for i, xy in positions.items():
        dx, dy = xy - positions[src]
        if abs(dx) < .033 and 0 < dy < PINCH_GAP:
            return i
    return None


def free_bank(board, source):
    return min((i for i in BANK if i not in board), key=lambda i: np.linalg.norm(XY[source]-XY[i]))


def arrange(board, answer):
    """Shortest path over occupied cells. A mismatched slot can block another digit.
    Collapse all irrelevant symbols to one token. Never move a correct digit.
    """
    start = tuple((board[i] if board[i] in answer else "*") if i in board else ""
                  for i in range(TURN+1))
    goal = {i: answer[j:j+1] for j, i in enumerate(SLOTS)}
    queue = [(0., start, ())]
    visited = set()
    while queue:
        cost, state, path = heappop(queue)
        if state in visited:
            continue
        visited.add(state)
        if not state[TURN] and all(state[i] == c for i, c in goal.items()):
            return path
        for i, token in enumerate(state):
            if not token or goal.get(i) == token:
                continue
            destinations = [d for d in SLOTS if not state[d] and goal[d] == token]
            if i not in BANK:
                destinations += [d for d in BANK if not state[d]]
            for d in destinations:
                after = list(state)
                after[d], after[i] = token, ""
                # One guarded transfer costs about 400 ticks. Distance breaks ties.
                weight = 400 + np.linalg.norm(XY[i]-XY[d])
                heappush(queue, (cost + weight, tuple(after), path + ((i, d),)))
    raise ValueError("No arrangement for observed digits")


class Planner:
    def __init__(self, method, visible, oracle=None):
        if method not in METHODS or (oracle is not None) != (method == "oracle"):
            raise ValueError("Only the labeled oracle may receive a mapping")
        self.method = method
        self.top = dict(visible)
        self.other = {i: oracle[c] for i, c in visible.items()} if oracle else {}
        self.compute_s = 0.

    @property
    def memory(self):
        return {(self.top[i] if self.top[i].isalpha() else c):
                (c if self.top[i].isalpha() else self.top[i]) for i, c in self.other.items()}

    def begin(self, word):
        self.word = word
        if self.method == "memoryless":
            self.other.clear()
        self.expression = self.answer = None
        self.rebuild = self.method in ("lazy", "memoryless")

    def record(self, src, dst, observed):
        previous = self.top[src]
        if dst == TURN:
            if previous.isalpha() == observed.isalpha() or self.other.get(src, observed) != observed:
                raise ValueError("Inconsistent flip observation")
            self.other.pop(src, None)
            self.other[dst] = previous
        elif observed != previous:
            raise ValueError("Transferred face changed")
        elif src in self.other:
            self.other[dst] = self.other.pop(src)
        self.top.pop(src)
        self.top[dst] = observed

    def next_action(self, positions=None):
        start = perf_counter()
        try:
            action = self._choose()
            if positions is None or action is None or action[1] != TURN:
                return action
            src = action[0]
            neighbor = blocker(src, positions)
            if neighbor is None:
                return action
            # A required letter or an untested answer candidate can be
            # inspected now. This uncovers the original target for free.
            letter = self.top[neighbor]
            useful = letter in self.word or (self.answer is not None and letter.isalpha())
            if (self.method == "clearance" and neighbor not in self.other and useful
                    and blocker(neighbor, positions) is None):
                return neighbor, TURN
            # All policies can make room via a perpendicular pick and
            # re-seat. Reject a move that cannot clear the measured gap.
            if XY[neighbor, 1] - positions[src][1] >= PINCH_GAP:
                return neighbor, neighbor
            if positions[src][1] - XY[src, 1] < .001:
                raise ValueError("Insufficient room to separate pair")
            return src, src
        finally:
            self.compute_s += perf_counter() - start

    def _choose(self):
        board, memory = self.top, self.memory
        optimize = self.method in ("planned", "clearance", "oracle")
        if self.rebuild:
            for i in SLOTS:
                if i in board:
                    return i, free_bank(board, i)
            self.rebuild = False
        unknown = [i for i in sorted(board) if i not in self.other]
        missing = [c for c in self.word if c not in memory]
        if not missing:
            self.expression = "".join(memory[c] for c in self.word)
            self.answer = calculate(self.expression)
        if TURN in board and not optimize:
            return TURN, free_bank(board, TURN)
        if self.method == "exhaustive" and unknown:
            return unknown[0], TURN
        if missing:
            for c in missing:
                for i in unknown:
                    if board[i] == c:
                        return (TURN, free_bank(board, TURN)) if TURN in board else (i, TURN)
            # Forgetting the previous prompt's associations can leave a
            # required letter under a visible number. Inspect such backs.
            if TURN in board:
                return TURN, free_bank(board, TURN)
            for i in unknown:
                if not board[i].isalpha():
                    return i, TURN
            raise ValueError("Required letter missing from observations")

        need = Counter(self.answer) - Counter(board.values())
        if need:
            # Free the work area. A freshly revealed digit can go straight
            # into the answer, even while other digits remain undiscovered.
            if TURN in board:
                for d, digit in zip(SLOTS, self.answer):
                    if digit == board[TURN] and d not in board:
                        return TURN, d
                return TURN, free_bank(board, TURN)
            for i, reverse in self.other.items():
                if reverse in need:
                    return i, TURN
            candidates = [i for i in unknown if board[i].isalpha()]
            if not candidates:
                raise ValueError("Insufficient digits")
            # With no prior on unseen faces, use the same spatial search
            # order for every non-oracle policy.
            return candidates[0], TURN

        if optimize:
            path = arrange(board, self.answer)
            return path[0] if path else None
        for j, d in enumerate(SLOTS):
            if d in board and (j >= len(self.answer) or board[d] != self.answer[j]):
                return d, free_bank(board, d)
        for d, digit in zip(SLOTS, self.answer):
            if d not in board:
                for i in BANK:
                    if board.get(i) == digit:
                        return i, d
                raise ValueError("Required digit missing from storage")
        return None
