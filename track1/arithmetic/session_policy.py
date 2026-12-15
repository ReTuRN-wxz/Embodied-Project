"""Dual-arm controller using RGB, calibration, current prompt and joint feedback."""
import numpy as np

from . import calculate
from .inspect_air import WATCH, SHOW, read_wrist
from .motion import MotionError
from .scan import LOOK, match_faces, reads
from .session_plan import HiddenDigit, SITES, SLOTS, arrange_digits, localize, uncover, vacant


class Controller:
    digital = False

    def report_answer(self):
        """Produce the expression from observation memory alone."""
        self.expression = "".join(self.memory[k] for k in self.word)
        self.answer = calculate(self.expression)
        self.event("solve", expression=self.expression, answer=self.answer)

    def __init__(self, arm, k, park, step, cameras, event, method):
        self.arm, self.k, self.park = arm, k, park
        self.step, self.cameras, self.event = step, cameras, event
        self.method = method
        self.memory = {}
        self.word = self.answer = self.expression = ""
        self.moves = self.inspections = 0

    def move(self, target, n):
        for _ in range(n):
            self.joints = self.step(target)

    def travel(self, src, dst, n, settle):
        for q in np.linspace(src, dst, n):
            self.move(q, 1)
        self.move(dst, settle)

    def remember(self, a, b):
        if a.isalpha() == b.isalpha():
            raise MotionError("Incompatible print pair")
        k, symbol = (a,b) if a.isalpha() else (b,a)
        if self.memory.get(k, symbol) != symbol:
            raise MotionError("Contradictory observation")
        self.memory[k] = symbol

    def scan(self, retry=False):
        self.event("scan", retry=retry)
        pose = LOOK.copy()
        if retry:
            pose[6] += .06  # change right shoulder pan while the left reference stays fixed
        self.move(pose, 90)
        images = self.cameras("left_wrist", "right_wrist")
        left, right = (reads(images[v]) for v in ("left_wrist", "right_wrist"))
        pairs = []
        for i, j, gap in match_faces(left, right, images, self.arm, self.joints):
            self.remember(left[i][1], right[j][1])
            pairs.append(dict(left=left[i][3].tolist(), right=right[j][3].tolist(), gap_m=gap))
        self.event("survey", left=[h[1] for h in left], right=[h[1] for h in right],
                   memory=self.memory.copy(), pairs=pairs)
        self.move(self.park, 88)

    def observe(self):
        rgb = self.cameras("front")["front"]
        self.rgb = rgb
        self.board = localize(rgb, self.k)
        self.free = vacant(rgb, self.k, self.board)

    def pickup(self, face):
        return list(self.arm.pinch(face.xy, face.yaw, .03*(face.level-1)))

    def reachable(self, face):
        try:
            self.pickup(face)
        except MotionError:
            return False
        return True

    def manipulate(self, src, dst=None, reason="inspect"):
        face = self.board[src]
        way = self.pickup(face)
        dest = list(self.arm.pinch(SITES[dst])) if dst is not None else None
        self.event(reason, glyph=face.glyph, src=src, dst=dst, level=face.level,
                   xy=face.xy.tolist())
        self.travel(self.park, np.r_[WATCH,way[0].target], 62, 20)
        for w in way[1:]:
            self.move(np.r_[WATCH,w.target], w.steps)
        if not self.arm._has_grip(self.joints[6:]):
            raise MotionError("Empty grip")
        held = np.r_[WATCH,way[-1].target]
        if dst is None:
            self.inspections += 1
            self.travel(held, np.r_[WATCH,SHOW], 87, 14)
            if not self.arm._has_grip(self.joints[6:]):
                raise MotionError("Lost grip")
            rgb = self.cameras("left_wrist")["left_wrist"]
            seen, cost = read_wrist(rgb, face.spin, not face.glyph.isalpha())
            self.remember(face.glyph, seen)
            self.event("read", glyph=face.glyph, observed=seen, cost=cost)
            self.travel(np.r_[WATCH,SHOW], held, 87, 14)
        else:
            self.moves += 1
            self.travel(held, np.r_[WATCH,dest[-1].target], 45, 14)
            way = dest
        if not self.arm._has_grip(self.joints[6:]):
            raise MotionError("Lost grip")
        for w in (way[2], way[1], way[0]):
            self.move(np.r_[WATCH,w.target], 38)
        self.travel(np.r_[WATCH,way[0].target], self.park, 68, 20)
        self.observe()
        if dst is not None and (dst not in self.board or self.board[dst].glyph != face.glyph):
            raise MotionError("Transfer failed RGB check")

    def solve(self, word, *, continuing=False):
        if self.method == "forget" and self.word:
            self.memory.clear()
        self.word, self.expression, self.answer = word, "", ""
        if not continuing:
            self.event("prompt", word=word, known=self.memory.copy())
        self.observe()
        rebuilding = self.method == "rebuild"
        rescanned = False
        for _ in range(24):
            missing = [c for c in dict.fromkeys(word) if c not in self.memory]
            if missing:
                src = next((i for c in missing for i,f in self.board.items()
                            if f.glyph == c and self.reachable(f)), None)
                if src is None:
                    # No reachable print. Try one alternative view (178 ticks)
                    # before a speculative unstacking transfer (445 ticks).
                    if not rescanned:
                        self.scan(retry=True)
                        self.observe()
                        rescanned = True
                        continue
                    self.manipulate(*uncover(self.board, self.free, word, self.reachable),
                                    reason="uncover")
                else:
                    self.manipulate(src)
                continue
            if self.digital:
                return self.report_answer()
            if not self.expression:
                self.expression = "".join(self.memory[c] for c in word)
                self.answer = calculate(self.expression)
                if not self.answer.isdecimal() or len(self.answer) > len(SLOTS):
                    raise MotionError("Answer outside display")
                self.event("solve", expression=self.expression, answer=self.answer)
            if not self.free or not any(i in self.board for i in SLOTS):
                rebuilding = False
            # Do not schedule a duplicate digit beyond reach or a rotated
            # print that would be released sideways. Preserve occupied sites.
            usable = {i:f for i,f in self.board.items() if i in SLOTS or
                      (f.glyph.isdigit() and not f.spin and self.reachable(f))}
            try:
                move = arrange_digits(usable, self.free, self.answer, rebuilding)
            except HiddenDigit:
                move = uncover(self.board, self.free, self.answer, self.reachable)
                self.manipulate(*move, reason="uncover")
                continue
            if move is None:
                return
            self.manipulate(*move, reason="place" if move[1] in SLOTS else "clear")
        raise MotionError("Action limit")
