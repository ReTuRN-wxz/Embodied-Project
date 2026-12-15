"""Online placement and local clearing. No mapping, simulation state or future words."""
from collections import Counter
from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

from .bench import FRONT
from .motion import MotionError
from .pile_pick import candidates
from .session_env import BANK, GOALS

SITES = np.vstack((BANK, GOALS))
SLOTS = tuple(range(len(BANK), len(SITES)))
TRANSFER_TICKS = 445


class HiddenDigit(MotionError):
    """More physical copies are needed than have been located so far."""


@dataclass
class Top:
    xy: np.ndarray
    level: int
    yaw: float
    glyph: str
    spin: int
    cost: float


def localize(rgb, k):
    # A free drop need not align to any of the nominal staging sites.
    board = {}
    for detection in candidates(rgb, k):
        face = Top(*detection)
        distances = np.linalg.norm(SITES - face.xy, axis=1)
        site = int(distances.argmin())
        if distances[site] > .016 or site in board:
            site = len(SITES) + len(board)
        board[site] = face
    return board


def vacant(rgb, k, board):
    # Unknown paint (including a blank side) still occupies space. Check the
    # destination and the open-jaw corridor on the calibrated table plane.
    occupied = np.ptp(rgb, axis=2) > 30
    free = []
    for i, xy in enumerate(BANK):
        if i in board:
            continue
        v, u = np.rint((xy-FRONT[:2])*k[0,0]/(FRONT[2]-.03) + k[[1,0],2]).astype(int)
        if occupied[v-35:v+36, max(0,u-38):u+68].mean() < .04:
            free.append(i)
    return free


def uncover(board, free, targets, reachable):
    """Expose one hidden face only when the current prompt needs more evidence."""
    options = []
    for i, face in board.items():
        if i in SLOTS or face.level < 2 or face.glyph in targets or not reachable(face):
            continue
        for dst in free:
            distance = np.linalg.norm(BANK[dst]-face.xy)
            if distance > .05:
                options.append((-face.level, distance, i, dst))
    if not options:
        raise MotionError("No reachable stack or free staging site")
    return min(options)[-2:]


def arrange_digits(board, free, answer, rebuild=False):
    """Return the first move of a minimum-tick path over currently visible digits.

    A stack becomes unknown after a lift. Its lower face must be observed before
    that site can be reused. A missing digit triggers a new observation.
    """
    goal = {slot:answer[j:j+1] for j, slot in enumerate(SLOTS)}
    # Include off-grid sources but never stage on an unknown surface.
    size = max(len(SITES), max(board, default=-1)+1)
    initial = ["#"]*size
    for i in [*free, *SLOTS]:
        initial[i] = ""
    for i, f in board.items():
        initial[i] = f.glyph
    if rebuild:
        for src in SLOTS:
            if src in board and free:
                return src, min(free, key=lambda d: np.linalg.norm(board[src].xy-BANK[d]))
    # If the next digit is hidden, first place a useful visible digit, ideally
    # exposing the next layer in the same operation.
    outstanding = [s for s, digit in goal.items() if initial[s] != digit]
    if not outstanding:
        return None
    if Counter(answer) - Counter(initial):
        direct = [(-f.level, i, s) for i,f in board.items() for s in outstanding
                  if f.glyph == goal[s] and not initial[s] and goal.get(i) != f.glyph]
        if direct:
            return min(direct)[1:]
        raise HiddenDigit("Hidden answer digit")
    queue = [(0, 0., tuple(initial), ())]
    visited = set()
    while queue:
        cost, distance, state, path = heappop(queue)
        if state in visited:
            continue
        visited.add(state)
        if all(state[s] == g for s, g in goal.items()):
            return path[0]
        for i, glyph in enumerate(state):
            if glyph in ("", "#") or goal.get(i) == glyph:
                continue
            destinations = [s for s in SLOTS if not state[s] and goal[s] == glyph]
            if i in SLOTS:
                destinations.extend(d for d in range(len(BANK)) if not state[d])
            for d in destinations:
                after = list(state)
                after[i] = "" if i < len(SITES) and (i not in board or board[i].level == 1) else "#"
                after[d] = glyph
                xy = board[i].xy if i in board and board[i].glyph == glyph else SITES[i]
                heappush(queue, (cost+TRANSFER_TICKS, distance+float(np.linalg.norm(xy-SITES[d])),
                                 tuple(after), path+((i, d),)))
    raise MotionError("No free transfer route")
