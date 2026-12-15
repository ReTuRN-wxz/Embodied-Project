"""Track objects between grasps and consider closed-loop recovery attempts."""
from dataclasses import replace

import numpy as np

from .active import QUARTER
from .clearing import Selective
from .tracks import Tracker


class Tracked(Selective):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.tracker = Tracker()
        self.recent_views = 0
        self.total_views = 0
        self.tries = 0

    def refresh(self):
        super().refresh()
        self.tracker.associate(self.rgb,self.k,self.faces)
        for (face,t),node in zip(self.previous,self.tracker.current,strict=True):
            t.inspected = node.done or t.pair() is not None
            if t.inspected:
                continue
            if node.axis is not None and face.glyph=="?" and not t.hints:
                expected = round((node.axis-face.yaw)/QUARTER)%2
                t.votes = [expected]*3
            if len(t.attempts)>1 and len(node.failures)<3:
                t.attempts.clear()

    def look(self,index):
        super().look(index)
        self.recent_views += 1
        self.total_views += 1

    def stages(self,left):
        yield from super().stages(left)
        for y in (.024,.088,.147):
            for x in (.135,.183,.232,.278):
                xy = np.array([x,.358-y if left else y])
                if self.site_clear(xy) and all(np.linalg.norm(f.xy-xy)>.054 for f in self.faces):
                    yield xy

    def execute(self,p,way):
        self.tries += 1
        self.recent_views = 0
        if p.action=="nudge":
            self.tracker.invalidate(self.paths[p.index][0],.09)
            return super().execute(p,way)
        f = self.faces[p.index]
        moved = self.moves
        before = self.inspections
        super().execute(p,way)
        stage = self.stage[0] if self.stage and self.moves>moved else None
        marks,learned = [],False
        if p.action=="inspect":
            *_,learned,marks = self.previous_action
        miss = self.inspections==before and self.moves==moved
        self.tracker.update(p.index,f.yaw+p.turn*QUARTER,stage,marks,learned,miss)

    def rank(self,options):
        # A previously successful read follows its observed landing. A miss
        # penalises the same approach until the local geometry changes.
        ordered = super().rank(options)
        adjusted = []
        missing = set(self.word)-self.memory.keys()
        for p in ordered:
            if p.action=="view":
                if self.recent_views>=2 and self.total_views>=4:
                    continue
                gain = p.gain if self.total_views<4 else p.gain*.42
                adjusted.append(replace(p,gain=gain))
                continue
            if p.action=="nudge":
                if self.tries>=4 and len(self.cleared)<3:
                    adjusted.append(replace(p,gain=p.gain*.68))
                continue
            node = self.tracker.current[p.index]
            f,t = self.previous[p.index]
            target = f.glyph in missing or bool(missing & t.marks)
            if node.done and not target and p.action=="inspect":
                continue
            if len(node.failures)>=3 and not target:
                continue
            gain,risk = p.gain,p.risk
            if p.action=="uncover" and not p.exposes and f.level==1:
                gain *= .5
            if f.level>1 and p.action=="inspect":
                gain += .75
            if f.glyph=="?" and t.axis is None and not target:
                gain *= .86
            if node.axis is not None and not node.done:
                gain += .6
            for angle in node.failures:
                if np.cos(angle-f.yaw-p.turn*QUARTER)>.9:
                    risk += 4.0
                else:
                    risk += .25
            adjusted.append(replace(p,gain=float(gain),risk=float(risk)))
        return sorted(adjusted,key=lambda p:-p.score)
