"""Active search using RGB, robot feedback and the current word only."""

import numpy as np

from .bench import BASE_SPACING, FRONT
from .decision import Evidence, Option, Timings, manipulations, view_option, visibility
from .explore import Choice, Explorer, VANTAGES, clearance
from .explore_vision import blanks, locations, projectors, side_marks
from .motion import MotionError, reach
from .scan import LOOK, match_faces, reads
from .session_env import BANK
from .session_plan import SITES, SLOTS

QUARTER = np.pi/2
VIEWS = (LOOK, *VANTAGES)


def for_arm(xy, left):
    return xy - [0., BASE_SPACING if left else 0.]


def track(previous, face):
    # Reuse evidence only at an unchanged position, height and heading.
    matched = [t for f,t in previous if f.glyph == face.glyph and f.level == face.level
               and np.linalg.norm(f.xy-face.xy)<.004 and abs(f.yaw-face.yaw)<.08]
    return matched[0] if len(matched)==1 else Evidence()


class Active(Explorer):
    """Choose one operation, execute, then refresh the decision from RGB."""
    reach_limit = .35
    ordering = "cost"
    def __init__(self, *args, timings=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.timings = timings or Timings()
        self.views = [list(projectors(dict(left_wrist=None,right_wrist=None),q,self.arm))
                      for q in VIEWS]
        self.previous = []
        self.prior_tops = {}
        self.last_tops = {}
        self.seen = []
        self.pending_stage = None
        self.sightings = []
        self.tried = []
        self.stage = None

    def detect(self):
        self.faces = list(self.board.values())
        self.faces.extend(f for f in blanks(self.rgb,self.k)
                          if all(np.linalg.norm(f.xy-g.xy)>.018 for g in self.faces))

    def refresh(self):
        self.observe()
        self.detect()
        self.tracks = [track(self.previous,f) for f in self.faces]
        self.previous = list(zip(self.faces,self.tracks))
        for f in self.faces:
            if f.glyph.isalpha():
                self.last_tops[f.glyph] = f
        if self.pending_stage is not None:
            xy,glyph = self.pending_stage
            for f,t in self.previous:
                if np.linalg.norm(f.xy-xy)<.014 and f.level==1 and f.glyph==glyph:
                    t.inspected = True
            self.pending_stage = None

    def side_evidence(self, f, t, cameras):
        t.hints.extend(side_marks(f,cameras))

    def look(self, index):
        pose = VIEWS[index]
        self.event("scan", retry=bool(self.seen), vantage=index)
        self.travel(self.park,pose,75,20)
        images = self.cameras("left_wrist","right_wrist")
        cameras = list(projectors(images,self.joints,self.arm))
        left,right = [reads(images[v]) for v in ("left_wrist","right_wrist")]
        for hits,(_,projection,_) in zip((left,right),cameras,strict=True):
            self.sightings.extend(locations(hits,projection,self.arm.wrist_intrinsics))
        pairs = []
        for i,j,gap in match_faces(left,right,images,self.arm,self.joints):
            x,y = left[i][1],right[j][1]
            if self.compatible(x,y):
                self.remember(x,y)
                pairs.append(dict(left=left[i][3].tolist(),right=right[j][3].tolist(),gap_m=gap))
        for i,side in visibility(self.faces,cameras):
            self.tracks[i].covered.add((index,side))
        for f,t in self.previous:
            if f.glyph != "?":
                continue
            self.side_evidence(f,t,cameras)
            pair = t.pair()
            if pair and self.compatible(*pair):
                self.remember(*pair)
                t.inspected = True
        self.seen.append(index)
        self.event("survey",vantage=index,left=[h[1] for h in left],right=[h[1] for h in right],
                   pairs=pairs,memory=self.memory.copy())
        self.travel(pose,self.park,75,20)

    def stages(self, left):
        for xy in BANK:
            xy = np.array([xy[0],BASE_SPACING-xy[1]]) if left else xy
            v,u = np.rint((xy-FRONT[:2])*self.k[0,0]/(FRONT[2]-.03)+self.k[[1,0],2]).astype(int)
            lo,hi = (-68,37) if left else (-37,68)
            crop = self.rgb[v-34:v+35,u+lo:u+hi]
            if crop.shape[:2] == (69,105) and np.mean(np.ptp(crop,axis=2)>30)<.04:
                yield xy

    def overflow(self, left):
        # Leave a second row outside the main pile for elevated blockers.
        for y in (.178,.115,.052):
            xy = np.array([.105, BASE_SPACING-y if left else y])
            if (self.site_clear(xy) and all(np.linalg.norm(g.xy-xy)>.05 for g in self.faces)):
                yield xy

    def destination(self, option):
        return self.stage if self.stage else (None,None)

    def covered_targets(self, missing, risks, stages):
        # A previously observed letter that disappears beneath a higher top
        # is a reason to clear that top. It is never evidence of a pair.
        visible = {f.glyph for f in self.faces}
        for ch in sorted(missing-visible):
            previous = self.prior_tops.get(ch)
            if previous is None:
                continue
            for i,(f,t) in enumerate(self.previous):
                if f.level<=previous.level or np.linalg.norm(f.xy-previous.xy)>.028:
                    continue
                for left in (False,True):
                    if not stages[left] and next(self.overflow(left),None) is None:
                        continue
                    for turn in range(4):
                        if (left,turn) not in t.attempts:
                            yield Option("uncover",i,7.,risks[i,turn],self.timings.transfer,left,turn)

    def approach(self, p, f):
        local = for_arm(f.xy,p.left)
        yaw = f.yaw+p.turn*QUARTER
        support = .03*(f.level-1)
        if p.action=="uncover" and self.prior_tops and f.level>1:
            return reach(self.arm,local,yaw,support)
        return list(self.arm.pinch(local,yaw,support))

    def rank(self, options):
        return sorted(options,key=lambda p:-p.score)

    def extra_clearances(self,missing,risks,stages):
        return ()

    def plan_action(self, missing, views_left):
        stages = [list(self.stages(left)) for left in (False,True)]
        risks = {(i,t):clearance(self.rgb,self.k,f,f.yaw+t*QUARTER,self.faces)
                 for i,f in enumerate(self.faces) for t in range(4)}
        picks = manipulations(self.faces,self.tracks,missing,self.sightings,risks,
                              [bool(s) for s in stages], self.timings)
        options = list(self.covered_targets(missing,risks,stages))
        options.extend(self.extra_clearances(missing,risks,stages))
        for p in picks:
            f = self.faces[p.index]
            if not self.digital and any(np.linalg.norm(f.xy-SITES[s])<.016 for s in SLOTS) and f.glyph.isdigit():
                # A previous answer may still need its reverse inspected.
                if self.tracks[p.index].inspected:
                    continue
            if np.linalg.norm(for_arm(f.xy,p.left))>self.reach_limit:
                continue
            options.append(p)
        if views_left:
            for n, geometry in enumerate(self.views):
                if n not in self.seen:
                    option = view_option(n,visibility(self.faces,geometry),self.tracks,missing,self.timings)
                    if option.gain > .04:
                        options.append(option)
        ordered = self.rank(options)
        if self.ordering=="gain":
            # Same feasible candidates, evidence and recovery logic. Break
            # equal-gain ties using the normal ordering in both treatments.
            ordered.sort(key=lambda p:-p.gain)
        elif self.ordering=="risk":
            ordered.sort(key=lambda p:-p.gain/(1+2*p.risk))
        for p in ordered:
            self.stage = None
            way = None
            if p.action=="nudge":
                way = self.extra_path(p)
                if not way:
                    continue
            elif p.action != "view":
                f = self.faces[p.index]
                try:
                    way = self.approach(p,f)
                except MotionError:
                    continue
                sites = stages[p.left]
                if f.level>1:
                    sites = [*sites,*self.overflow(p.left)]
                for xy in sites:
                    if np.linalg.norm(xy-f.xy)<.05:
                        continue
                    try:
                        place = list(self.arm.pinch(for_arm(xy,p.left),np.pi if p.left else 0.))
                    except MotionError:
                        continue
                    self.stage = xy,place
                    break
                if (p.action=="inspect" and f.glyph.isalpha() and f.level==1
                        and not p.exposes and f.glyph in missing):
                    self.stage = None
                if p.action == "uncover" and not self.stage:
                    continue
            alternatives = {}
            for other in ordered:
                if other.action != p.action:
                    alternatives.setdefault(other.action,other.log())
            self.event("decision",missing=sorted(missing),chosen=p.log(),
                       alternatives=list(alternatives.values()),faces=len(self.faces),
                       targets=[self.faces[j].xy.tolist() for j in p.exposes])
            return p, way
        raise MotionError("No reachable search action")

    def execute(self, p, way):
        f,t = self.previous[p.index]
        t.attempts.add((p.left,p.turn))
        if p.action=="uncover":
            self.transfer(f,p.left,way,self.stage[1],self.stage[0],"uncover")
        else:
            option = Choice(f,p.left,p.turn,p.score,p.risk,t.hints)
            before = self.moves
            learned = self.probe(option,way)
            t.inspected = bool(learned) or len(t.attempts)>=2
            if self.stage and learned and self.moves>before:
                self.pending_stage = self.stage[0],f.glyph
        self.sightings = []
        self.seen = []
        # Drop all local visual predictions in the disturbed area. An unchanged
        # failed grasp keeps its attempted headings but can be observed again.
        for other,evidence in self.previous:
            if np.linalg.norm(other.xy-f.xy)<.064:
                evidence.covered.clear()
                evidence.hints.clear()
                evidence.votes.clear()

    def transfer(self, f, left, way, place, dst, reason):
        """Execute an already checked pick and release with one arm."""
        self.event(reason,glyph=f.glyph,xy=f.xy.tolist(),holder="left" if left else "right",
                   dst=dst.tolist() if isinstance(dst,np.ndarray) else dst)
        def pair(q):
            return np.r_[q,self.park[6:]] if left else np.r_[self.park[:6],q]
        self.travel(self.park,pair(way[0].target),62,20)
        for w in way[1:]:
            self.move(pair(w.target),w.steps)
        if not .09 < self.joints[5 if left else 11] < .50:
            self.event("miss")
            self.move(pair(way[0].target),30)
            self.travel(pair(way[0].target),self.park,68,20)
            return False
        self.travel(pair(way[-1].target),pair(place[-1].target),45,14)
        for w in (place[2],place[1],place[0]):
            self.move(pair(w.target),38)
        self.travel(pair(place[0].target),self.park,68,20)
        self.moves += 1
        return True

    def site_clear(self, xy):
        # Keep the release pad clear of both detected and unidentified blocks.
        v,u = np.rint((xy-FRONT[:2])*self.k[0,0]/(FRONT[2]-.03)+self.k[[1,0],2]).astype(int)
        crop = self.rgb[v-24:v+25,u-24:u+25]
        return crop.shape[:2]==(49,49) and np.mean(np.ptp(crop,axis=2)>30)<.035

    def solve(self, word):
        # Carry the last visible locations from earlier prompts into this one.
        self.prior_tops = self.last_tops.copy()
        self.word,self.expression,self.answer = word,"",""
        self.event("prompt",word=word,known=self.memory.copy())
        self.tried = []
        self.seen = []
        self.sightings = []
        self.refresh()
        moves = views = 0
        while True:
            missing = set(word)-self.memory.keys()
            if not missing:
                return self.report_answer()
            if moves >= self.probes:
                raise MotionError("Exploration limit")
            p,way = self.plan_action(missing,views<self.probes+2)
            if p.action=="view":
                self.look(p.index)
                views += 1
            else:
                self.execute(p,way)
                moves += 1
                self.refresh()
