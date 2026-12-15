"""A bounded separation action for clutter that has resisted a pinch."""
import numpy as np

from .active import for_arm
from .bench import FRONT
from .border import Border
from .clearing import build_push
from .decision import Option


def directions(rgb,k,xy):
    foreground = np.ptp(rgb,axis=2)>30
    def fill(pt,radius):
        v,u = np.rint((pt-FRONT[:2])*k[0,0]/(FRONT[2]-.03)+k[[1,0],2]).astype(int)
        area = foreground[v-radius:v+radius,u-radius:u+radius]
        return area.mean() if area.shape==(2*radius,2*radius) else 1.
    for angle in np.pi/4*np.arange(8):
        direction = np.array([np.cos(angle),np.sin(angle)])
        goal = xy+.057*direction
        if not (.124<goal[0]<.304 and .04<goal[1]<.321):
            continue
        cost = fill(goal,34)+.55*fill(xy-.036*direction,21)
        for left in (False,True):
            distance = max(np.linalg.norm(for_arm(p,left)) for p in (xy,goal))
            if distance<.32:
                yield float(cost+.4*distance),direction,left


class Sweep(Border):
    """Consider a low sweep toward an observed free patch after a failed grasp."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.slides = []

    def rank(self,options):
        ranked = super().rank(options)
        self.slide_index = len(self.paths)
        if len(self.slides)>=3:
            return ranked
        missing = set(self.word)-self.memory.keys()
        for i,(f,t) in enumerate(self.previous):
            if f.level!=1 or f.xy[0]<.112 or t.inspected:
                continue
            direct = bool((t.marks|{f.glyph}) & missing)
            if not direct and any(ch.isalpha() for ch in t.marks|{f.glyph}):
                continue
            if not self.tracker.current[i].failures:
                continue
            if any(np.linalg.norm(pt-f.xy)<.056 for pt in self.slides):
                continue
            for cost,d,left in directions(self.rgb,self.k,f.xy):
                if cost>.57:
                    continue
                reward = 1.95 if direct else .42
                ranked.append(Option("nudge",len(self.paths),reward,.21+cost,300,left))
                self.paths.append((f.xy,d))
        return sorted(ranked,key=lambda p:-p.score)

    def extra_path(self,p):
        if p.index<self.slide_index:
            return super().extra_path(p)
        xy,d = self.paths[p.index]
        return build_push(self.arm,xy,d,p.left,height=.020)

    def on_recovery(self,p):
        if p.index<self.slide_index:
            return super().on_recovery(p)
        xy,d = self.paths[p.index]
        self.slides.append(xy)
        self.event("separate",xy=xy.tolist(),direction=d.tolist())
