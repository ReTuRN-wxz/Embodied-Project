"""Active search with partial face recovery and wrist-axis evidence."""
from dataclasses import replace

import numpy as np

from .active import Active, QUARTER, for_arm
from .geometry import recover, side_observations
from .motion import MotionError, reach


class Fusion(Active):
    """Estimate graspability from calibrated RGB and predicted wrist kinematics."""
    def detect(self):
        self.faces = list(recover(self.rgb,self.k,keep_ambiguous=getattr(self,"keep_ambiguous",False)))
        for face in self.board.values():
            if all(np.linalg.norm(face.xy-g.xy)>.018 for g in self.faces):
                self.faces.append(face)

    def side_evidence(self,f,t,cameras):
        marks,votes = side_observations(f,cameras,self.rgb,self.k)
        t.hints.extend(marks)
        t.votes.extend(votes)

    def approach(self,p,f):
        yaw = f.yaw+p.turn*QUARTER
        local = for_arm(f.xy,p.left)
        way = reach(self.arm,local,yaw,.03*(f.level-1))
        tip = self.arm._tip_transform(way[1].target[:5])
        axis = np.array([-np.sin(yaw),np.cos(yaw),0.])
        if abs(tip[:3,0]@axis)<.971:
            raise MotionError("Inaccurate closing axis")
        return way

    def rank(self,options):
        estimates = []
        for option in options:
            if option.action=="view":
                estimates.append(option)
                continue
            f,t = self.previous[option.index]
            if len(t.attempts)>=2 and not option.exposes:
                continue
            distance = np.linalg.norm(for_arm(f.xy,option.left))
            risk = option.risk + max(0.,distance-.27)*3
            gain = option.gain
            if f.glyph == "?":
                risk += max(0.,f.cost-.16)
                if not t.hints and t.axis is not None:
                    gain *= 1.35
            if f.level>1:
                gain += .5
            if option.action=="uncover" and not option.exposes:
                gain *= .72
            estimates.append(replace(option,risk=float(risk),gain=float(gain)))
        return super().rank(estimates)
