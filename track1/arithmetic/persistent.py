"""Reacquire the released object and use partial reads to rule out candidates."""
from dataclasses import replace

import numpy as np

from .bench import BASE_SPACING, FRONT
from .retrieval import Retrieval
from .tracks import Tracker


class ReleaseTracker(Tracker):
    def match_radius(self,node):
        if node.staged:
            return .048
        return .023 if node.done or node.letter else .016

    def invalidate(self,origin,radius):
        # A short push may disturb a neighbour. Re-estimate its orientation.
        # Keep identity evidence only for an observed nearby color match.
        for node in self.nodes:
            if np.linalg.norm(node.point-origin)<radius:
                node.axis = None
                node.failures.clear()

    def update(self,index,angle,stage,marks,learned,miss):
        super().update(index,angle,stage,marks,learned,miss)
        node = self.current[index]
        if not miss:
            if stage is None:
                # A return to the source can also land off centre or fall down
                # a level. Let closer untouched tracks claim their objects first.
                node.staged = True
            for mark in marks:
                if mark and mark.isalpha():
                    node.letter = mark


class Persistent(Retrieval):
    reach_limit = .368
    pull_risk_limit = 2.5

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.tracker = ReleaseTracker()

    def stages(self,left):
        # First fill the perimeter so the central workspace remains accessible.
        for y in (.006,.075):
            for x in (.123,.171,.219,.267,.309):
                xy = np.array([x,BASE_SPACING-y if left else y])
                v,u = np.rint((xy-FRONT[:2])*self.k[0,0]/(FRONT[2]-.03)
                              +self.k[[1,0],2]).astype(int)
                lo,hi = (-75,32) if left else (-32,75)
                patch = self.rgb[v-31:v+32,u+lo:u+hi]
                if (patch.shape[:2]==(63,107) and np.mean(np.ptp(patch,axis=2)>30)<.035
                        and all(np.linalg.norm(f.xy-xy)>.044 for f in self.faces)):
                    yield xy
        yield from super().stages(left)

    def refresh(self):
        super().refresh()
        missing = set(self.word)-self.memory.keys()
        for (f,t),node in zip(self.previous,self.tracker.current,strict=True):
            if f.glyph.isalpha():
                node.letter = f.glyph
                node.done = f.glyph in self.memory
            elif t.marks & missing:
                node.done = False
                node.letter = None
            t.inspected = node.done or bool(node.letter and node.letter not in missing)

    def rank(self,options):
        missing = set(self.word)-self.memory.keys()
        ranked = []
        for p in super().rank(options):
            if p.action=="inspect":
                node = self.tracker.current[p.index]
                face,t = self.previous[p.index]
                if node.letter in missing and not node.done:
                    p = replace(p,gain=p.gain+4.)
                if (t.inspected and face.glyph not in missing and not t.marks & missing):
                    continue
            ranked.append(p)
        return sorted(ranked,key=lambda p:-p.score)
