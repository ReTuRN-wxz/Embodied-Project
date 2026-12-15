"""Inward recovery and sparse rescanning for freely dropped blocks."""
import numpy as np

from track1.arm_spec import HOME
from .active import for_arm
from .decision import Option
from .tracked import Tracked


def pull_path(arm, local):
    """Approach just beyond the perimeter and draw inward with closed jaws."""
    radius = np.linalg.norm(local)
    axis = local/radius
    side = np.r_[-axis[1],axis[0],0.]
    pitch = 34 if radius<.36 else 46
    q = HOME[:5]
    path = []
    for offset,z in ((.028,.082),(.028,.020),(-.018,.020),(-.067,.020),(-.068,.095)):
        point = np.r_[(radius+offset)*axis,z]-.008*side
        q,err = arm._solve(point,q,pitch,side)
        if err > (.014 if z>.05 else .006):
            return None
        path.append(np.r_[q,0.])
    return path


class Retrieval(Tracked):
    """Reserve wrist surveys for newly exposed surfaces and recover outliers."""
    pull_risk_limit = 1.3
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.survey_at = -5
        self.pulls = []

    def look(self,index):
        super().look(index)
        self.survey_at = self.tries

    def rank(self,options):
        ranked = super().rank(options)
        self.push_count = len(self.paths)
        if self.total_views>=4 and self.tries-self.survey_at<5:
            ranked = [p for p in ranked if p.action!="view"]
        missing = set(self.word)-self.memory.keys()
        for i,(f,t) in enumerate(self.previous):
            if f.level!=1 or len(self.pulls)>=6:
                continue
            known = {f.glyph}|t.marks
            direct = bool(known & missing)
            if not direct and (t.inspected or any(ch.isalpha() for ch in known)):
                continue
            if any(np.linalg.norm(f.xy-pt)<.042 for pt in self.pulls):
                continue
            left = bool(f.xy[1]>.179)
            local = for_arm(f.xy,left)
            radius = np.linalg.norm(local)
            if not .314<radius<.41:
                continue
            axis = -local/radius
            # Suppress movement into another tower or a closely packed row.
            risk = 0.
            for j,other in enumerate(self.faces):
                delta = other.xy-f.xy
                if i!=j and -.045<delta@axis<.127:
                    if abs(delta@[axis[1],-axis[0]])<.043:
                        risk += .6*other.level
            if risk>self.pull_risk_limit:
                continue
            gain = 5. if direct else .48
            if radius<.346:
                gain *= .28
            ranked.append(Option("nudge",len(self.paths),gain,.25+risk,300,left))
            self.paths.append((f.xy,axis))
        return sorted(ranked,key=lambda p:-p.score)

    def extra_path(self,p):
        if p.index<self.push_count:
            return super().extra_path(p)
        return pull_path(self.arm,for_arm(self.paths[p.index][0],p.left))

    def on_recovery(self,p):
        xy,d = self.paths[p.index]
        self.pulls.append(xy)
        self.event("pull",xy=xy.tolist(),direction=d.tolist())

    def execute(self,p,way):
        if p.action=="nudge" and p.index>=self.push_count:
            self.on_recovery(p)
        super().execute(p,way)
