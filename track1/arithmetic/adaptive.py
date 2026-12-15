"""Closed-loop dual-arm search with observation reuse and measured joint timing."""
from dataclasses import replace

import numpy as np

from track1.arm_spec import TARGET_DELTA_LIMIT
from .active import QUARTER, for_arm
from .decision import Timings
from .fusion import Fusion
from .motion import MotionError


def single_hint(hints, left, turn):
    """Which of the two in-hand views is still needed after reading a side?"""
    reliable = {(s,ch) for s,ch,e in hints if e<.115 and (s-turn)%2==0}
    if len(reliable)!=1:
        return None
    side,ch = next(iter(reliable))
    # The two arms show their +x and -x faces in opposite orders.
    first_known = ((side-turn)%4 == 0) == left
    return ch,int(first_known)


class Adaptive(Fusion):
    """Each operation still drives ordinary position targets through the runner."""
    move_margin = 7
    min_hold = 18
    travel_margin = 1.07
    travel_hold = 10
    def __init__(self,*args,**kwargs):
        kwargs.setdefault("timings", Timings(view=125,inspect=375,both=440,transfer=290))
        super().__init__(*args,**kwargs)
        self.rate = np.tile(TARGET_DELTA_LIMIT,2)
        self.command = self.park.copy()
        self.previous_action = None
        self.issued = 0

    def move(self, target, n):
        # Keep the full simulator rate limit, shorten long fixed holds only.
        needed = int(np.ceil(np.max(np.abs(target-self.command)/self.rate)))
        frames = n if n<=1 else max(needed+self.move_margin, min(n,self.min_hold))
        super().move(target,frames)
        self.command = np.array(target,copy=True)
        self.issued += frames

    def travel(self, src, dst, n, settle):
        needed = np.max(np.abs(dst-src)/self.rate)
        frames = max(23,int(np.ceil(self.travel_margin*needed))+1)
        for q in np.linspace(src,dst,frames):
            self.move(q,1)
        # The robot should come to rest before reading the camera.
        super().move(dst,self.travel_hold)
        self.issued += self.travel_hold
        self.command = np.array(dst,copy=True)

    def stages(self,left):
        yield from super().stages(left)
        yield from self.overflow(left)

    def presentation(self, option):
        poses,marks = super().presentation(option)
        if len(poses)==2:
            prior = single_hint(option.hints,option.left,option.turn)
            if prior:
                ch,index = prior
                return (poses[index],),[ch]
        return poses,marks

    def refresh(self):
        super().refresh()
        if not self.previous_action:
            return
        origin,glyph,left,turn,stage,pair,marks = self.previous_action
        self.previous_action = None
        # Preserve a tentative axis after an unsuccessful read, only at a
        # verified source or landing point. Do not infer identity from paint.
        for f,t in self.previous:
            original = np.linalg.norm(f.xy-origin)<.009
            parked = stage is not None and np.linalg.norm(f.xy-stage)<.012
            if f.glyph!=glyph or not (original or parked):
                continue
            if pair:
                t.inspected = True
            elif glyph=="?" and len(marks)==2 and not any(marks):
                # A double blank often means the jaws hid both printed faces.
                alternate = 1 if parked else (turn+1)%2
                t.votes.extend([alternate]*2)
            elif glyph=="?" and len(marks)==2 and any(marks):
                for i,mark in enumerate(marks):
                    if mark is None:
                        continue
                    direction = (2 if left else 0) if parked else turn
                    direction = (direction+(0 if (i==0)==left else 2))%4
                    t.hints.append((direction,mark,.15))

    def probe(self,option,way):
        marks = []
        original = self.event
        def capture(action,**details):
            if action=="peek":
                marks.append(details["observed"])
            original(action,**details)
        before = self.moves
        self.event = capture
        try:
            learned = super().probe(option,way)
        finally:
            self.event = original
        stage = self.stage[0] if self.stage and self.moves>before else None
        self.previous_action = (option.face.xy,option.face.glyph,option.left,
                                option.turn,stage,learned,marks)
        return learned

    def rank(self,options):
        adjusted = []
        for p in super().rank(options):
            if p.action=="view":
                adjusted.append(p)
                continue
            f,t = self.previous[p.index]
            if t.inspected and p.action=="inspect" and f.glyph not in self.word:
                continue
            gain = p.gain
            ticks = p.ticks
            if f.glyph=="?" and p.action=="inspect" and single_hint(t.hints,p.left,p.turn):
                ticks = self.timings.inspect
            if t.attempts:
                gain /= 1+len(t.attempts)
            if p.action=="inspect" and f.glyph!="?" and not f.glyph.isalpha():
                gain += .45
            adjusted.append(replace(p,gain=gain,ticks=ticks))
        return sorted(adjusted,key=lambda p:-p.score)
