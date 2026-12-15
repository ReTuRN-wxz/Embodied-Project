"""Diversify the next attempt after a grasp returns an incomplete reading."""
from collections import defaultdict
from dataclasses import replace

import numpy as np

from .active import QUARTER
from .explore import Explorer
from .registered import Registered


def discount(history,left,angle):
    """Prefer a new holder or heading over repeating the same presentation."""
    similar = sum(side==left and np.cos(angle-old)>.86 for side,old in history)
    same_arm = sum(side==left for side,_ in history)
    return 1./((1+2*similar)*(1+.25*same_arm)*(1+max(0,len(history)-2)))


class Retry(Registered):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.incomplete = defaultdict(list)

    def visible_letter(self,index):
        face,t = self.previous[index]
        if face.glyph.isalpha():
            return face.glyph
        letters = {ch for ch in t.marks if ch.isalpha()}
        key = self.tracker.current[index].letter
        if key:
            letters.add(key)
        return next(iter(letters)) if len(letters)==1 else None

    def presentation(self,option):
        if option.face.glyph=="?" and any(self.incomplete.get(ch) for _,ch,_ in option.hints):
            return Explorer.presentation(self,option)
        return super().presentation(option)

    def execute(self,p,way):
        if p.action!="inspect":
            return super().execute(p,way)
        before = self.inspections
        letter = self.visible_letter(p.index)
        angle = self.faces[p.index].yaw+p.turn*QUARTER
        super().execute(p,way)
        if self.inspections==before:
            return  # Existing miss handling already penalizes failed grasps.
        *_,learned,marks = self.previous_action
        observed = {m for m in marks if m and m.isalpha()}
        if letter:
            observed.add(letter)
        if not learned and len(observed)==1:
            key = observed.pop()
            self.incomplete[key].append((p.left,angle))
            self.event("partial_read",letter=key,count=len(self.incomplete[key]))

    def rank(self,options):
        ranked = []
        for p in super().rank(options):
            if p.action=="inspect":
                history = self.incomplete.get(self.visible_letter(p.index))
                if history:
                    face = self.faces[p.index]
                    angle = face.yaw+p.turn*QUARTER
                    factor = discount(history,p.left,angle)
                    ticks = self.timings.both if face.glyph=="?" else p.ticks
                    p = replace(p,gain=float(p.gain*factor),ticks=ticks)
            ranked.append(p)
        return sorted(ranked,key=lambda p:-p.score)
