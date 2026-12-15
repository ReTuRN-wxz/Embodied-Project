"""Goal-directed search with direct transitions, wrist rechecks and late recovery."""
import numpy as np

from .active import QUARTER, for_arm
from .explore import clearance
from .border import Border
from .clearing import build_push, rank_pushes
from .decision import Option
from .geometry import recover
from .motion import MotionError
from .recheck import Recheck


def corridor(xy,direction,faces):
    """Keep the predicted landing area on the table and clear of other tops."""
    end = xy+.055*direction
    if not (.115<end[0]<.326 and .014<end[1]<.344):
        return False
    for f in faces:
        delta = f.xy-xy
        if np.linalg.norm(delta)<.022:
            continue
        if -.050<delta@direction<.092 and abs(delta@[direction[1],-direction[0]])<.039:
            return False
    return True


class Flow(Recheck,Border):
    # Use the boundary camera only when normal search has no feasible action.
    edge_visits = 0

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.recovered = []

    def detect(self):
        super().detect()
        if self.tile is None:
            return
        # A near-edge top can straddle the seam between the front camera
        # and the wrist reconstruction. Fit against the joined image too.
        for face in recover(self.rgb,self.k,single_layer=True,keep_ambiguous=True):
            if (.065<face.xy[0]<.14 and .045<face.xy[1]<.313
                    and all(np.linalg.norm(face.xy-other.xy)>.02 for other in self.faces)):
                self.faces.append(face)

    def free_neighbor(self,missing):
        # The nominal blocker test only rewards moving a neighbor if all
        # approaches appear blocked. After real misses the estimates may
        # be optimistic. Consider the closest observed obstruction instead.
        candidates = []
        for i,(face,track) in enumerate(self.previous):
            key = self.visible_letter(i)
            node = self.tracker.current[i]
            if (track.inspected or (key and key not in missing)
                    or not (node.failures or track.attempts)):
                continue
            for j,(other,t) in enumerate(self.previous):
                if (j==i or other.level<face.level or self.visible_letter(j) in missing
                        or self.tracker.current[j].failures):
                    continue
                distance = np.linalg.norm(face.xy-other.xy)
                if distance>.057 or not (t.inspected or self.visible_letter(j)):
                    continue
                if any(np.linalg.norm(other.xy-p)<.026 for p in self.recovered):
                    continue
                for left in (True,False):
                    if np.linalg.norm(for_arm(other.xy,left))>.345:
                        continue
                    for turn in range(4):
                        if (left,turn) in t.attempts:
                            continue
                        risk = clearance(self.rgb,self.k,other,other.yaw+turn*QUARTER,self.faces)
                        if risk>1.1:
                            continue
                        gain = (.060-distance)*100*(2 if key else 1)
                        candidates.append(Option("uncover",j,float(gain),float(risk),
                                                 self.timings.transfer,left,turn,(i,)))
        for p in sorted(candidates,key=lambda opt:-opt.score):
            face = self.faces[p.index]
            try:
                way = self.approach(p,face)
            except MotionError:
                continue
            for xy in self.stages(p.left):
                if np.linalg.norm(xy-face.xy)<.065:
                    continue
                try:
                    release = list(self.arm.pinch(for_arm(xy,p.left),np.pi if p.left else 0.))
                except MotionError:
                    continue
                self.recovered.append(face.xy.copy())
                self.stage = xy,release
                return p,way
        return None

    def proposals(self,missing):
        for i,(face,track) in enumerate(self.previous):
            key = self.visible_letter(i)
            if face.level!=1 or (key and key not in missing) or (track.inspected and not key):
                continue
            if not (key or track.attempts or self.tracker.current[i].failures):
                continue
            for direction in np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]):
                for left in (True,False):
                    local = for_arm(face.xy,left)
                    gain = (4. if key else .8)-np.linalg.norm(local+.055*direction)
                    yield gain,face.xy,direction,left
        # Residual colored patches can be tilted blocks which have never
        # generated a grasp candidate. Try a lower contact than the normal
        # upper-layer nudge, only in a predicted clear corridor.
        for quality,xy,d,left in rank_pushes(self.rgb,self.k,self.faces):
            if quality>.25:
                yield quality,xy,d,left

    def alternate_grasp(self,missing,final=False):
        # A failed axis prediction or a stale attempt mask can suppress all
        # grasp options. Reconsider only unresolved faces, once per location.
        trials = []
        for i,(face,track) in enumerate(self.previous):
            key = self.visible_letter(i)
            if (track.inspected and not final) or (key and key not in missing):
                continue
            if any(np.linalg.norm(face.xy-prev)<.024 for prev in self.recovered):
                continue
            node = self.tracker.current[i]
            if not final and not (key or track.attempts or node.failures):
                continue
            for left in (False,True):
                reach = np.linalg.norm(for_arm(face.xy,left))
                if reach>self.reach_limit:
                    continue
                for turn in range(4):
                    yaw = face.yaw+turn*QUARTER
                    risk = clearance(self.rgb,self.k,face,yaw,self.faces)
                    if risk>1.65:
                        continue
                    # An unconfirmed side-axis vote can be wrong. Rank new
                    # directions and holders first, retaining clearance tests.
                    repeat = (left,turn) in track.attempts
                    known_axis = bool(track.hints) and track.axis!=turn%2
                    if known_axis and not final:
                        continue
                    penalty = 1+2*repeat+sum(np.cos(yaw-a)>.9 for a in node.failures)
                    gain = (4. if key else 1.)/penalty
                    trials.append(Option("inspect",i,float(gain),float(risk),self.timings.both,left,turn))
        for p in sorted(trials,key=lambda opt:-opt.score):
            face = self.faces[p.index]
            try:
                way = self.approach(p,face)
            except MotionError:
                continue
            self.recovered.append(face.xy.copy())
            return p,way
        return None

    def recovery(self,missing,views_left):
        self.stage = None
        if views_left and self.tile is None and self.visits<2:
            return Option("view",len(self.views),.25,0.,self.timings.view),None
        if len(self.recovered)>=3:
            return None
        neighbor = self.free_neighbor(missing)
        if neighbor is not None:
            return neighbor
        alternate = self.alternate_grasp(missing)
        if alternate is not None:
            return alternate
        for gain,xy,d,left in sorted(self.proposals(missing),key=lambda item:-item[0]):
            if any(np.linalg.norm(xy-prev)<.035 for prev in self.recovered):
                continue
            if not corridor(xy,d,self.faces):
                continue
            if np.linalg.norm(for_arm(xy,left))>.345:
                continue
            path = build_push(self.arm,xy,d,left,height=.024)
            if path is None:
                continue
            self.paths = [(xy,d)]
            self.push_count = 1
            self.recovered.append(xy.copy())
            return Option("nudge",0,float(gain),.4,300,left),path
        return None

    def plan_action(self,missing,views_left):
        try:
            return super().plan_action(missing,views_left)
        except MotionError as exc:
            if str(exc)!="No reachable search action":
                raise
            result = self.recovery(missing,views_left)
            if result is None:
                raise
        p,way = result
        self.event("recovery",kind=p.action)
        self.event("decision",missing=sorted(missing),chosen=p.log(),
                   alternatives={},faces=len(self.faces),targets=[])
        return p,way


class Swift(Flow):
    """Simulation-only timing experiment using Tempo holds on Flow's paths.

    Leave decision costs, camera evidence, arm rate limits, clearance tests,
    search budget and the scorer unchanged. Short holds can affect contacts.
    """
    move_margin = 5
    min_hold = 13
    travel_margin = 1.025
    travel_hold = 6


class Rescue(Swift):
    """Revisit a potentially misassociated track only after Flow gives up."""

    def recovery(self,missing,views_left):
        action = super().recovery(missing,views_left)
        if action is not None or len(self.recovered)>=9:
            return action
        # Allow stale inspection/axis hints to be challenged. Keep the
        # location blacklist, clearance, reach, IK and visible-letter filter.
        return self.alternate_grasp(missing,final=True)


class Parked(Flow):
    """Same search as Flow, retaining the original transit and return behavior."""
    short_transits = False
