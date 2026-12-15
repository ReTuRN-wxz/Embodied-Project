"""Bounded target search for unstructured piles using RGB and joint state."""
from dataclasses import dataclass

import numpy as np

from .bench import BASE_SPACING, FRONT
from .explore_vision import blanks, held_side, locations, projectors, same_paint, side_marks
from .inspect_air import SHOW, WATCH
from .motion import MotionError
from .scan import LOOK, reads, match_faces
from .session_env import BANK
from .session_plan import SLOTS, Top
from .session_policy import Controller

# Dual joint targets (left first). Camera visits and presentations use
# calibrated SO-101 kinematics. There is no object-pose feedback.
VANTAGES = (
    np.array([.4553, -.29, .0639, 1.4424, 2.841, 0.,
              -.4603, -.0271, -.2787, 1.6554, .0577, 0.]),
    np.array([.9864, -1.7171, 1.0953, 1.3121, .0215, 0.,
              -.9805, -1.4058, .9309, 1.298, -2.7438, 0.]),
    np.array([.4337, -1.3198, .907, 1.2741, -2.7438, 0.,
              -.4231, -1.5971, 1.0609, 1.2735, .031, 0.]),
)
SIDE_A = np.array([.944, -1.4521, .3646, 1.1959, 1.5953, 0.,
                   -.872, -1.1001, .4888, .9731, -.5379, 0.])
SIDE_B = np.array([.9241, -1.0745, -.0973, 1.4529, 1.8471, 0.,
                   -.8018, -1.0387, .3959, .9556, 2.441, 0.])
LEFT_A = np.array([.8825,-.8791,.1529,1.2775,.7014,0.,
                   -.9283,-1.4339,.3378,1.2223,1.3309,0.])
LEFT_B = np.array([.79,-1.4883,1.1651,.0465,2.841,0.,
                   -.9455,-1.7453,.7935,1.055,-1.6566,0.])
LEFT_BASE = np.array([1.4214,-1.7453,.7738,.9396,2.,0.,
                      -1.2632,-1.7453,.3707,1.4508,-.0296,0.])


@dataclass
class Choice:
    face: Top
    left: bool
    turn: int
    utility: float
    risk: float
    hints: list


def clearance(rgb, k, face, angle, others):
    """Estimate jaw interference in the plane of the proposed pinch."""
    axis = np.array([-np.sin(angle), np.cos(angle)])
    lateral = np.array([axis[1],-axis[0]])
    # Fixed finger and swept region of the opening jaw.
    along, across = np.meshgrid(np.r_[np.arange(-30,-17,2), np.arange(18,51,2)],
                                np.arange(-12,13,2))
    offsets = (np.outer(along.ravel(),axis) + np.outer(across.ravel(),lateral))*.001
    pixels = (offsets+face.xy-FRONT[:2])*k[0,0]/(FRONT[2]-.03*face.level)+k[[1,0],2]
    v,u = pixels.astype(int).T
    good = (u>=0)&(u<rgb.shape[1])&(v>=0)&(v<rgb.shape[0])
    blocked = np.ptp(rgb[v[good],u[good]],axis=1)>28
    risk = float((blocked.sum()+.3*(~good).sum())/len(good))
    if face.level > 1:
        risk *= .25  # A lower neighbour can be visible beneath a raised jaw.
    for other in others:
        delta = other.xy-face.xy
        if (other.level >= face.level and np.linalg.norm(delta)>.019 and
                abs(delta@lateral) < .026 and -.041 < delta@axis < .058):
            risk += .55
    return risk


class Explorer(Controller):
    """Seek the current word only. Recompute all candidates after a disturbance."""
    def __init__(self, *args, probes=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.probes = probes

    def scan(self, retry=False):
        self.views = []
        self.sightings = []
        visits = (LOOK, *VANTAGES) if not retry else (LOOK, VANTAGES[2], VANTAGES[0])
        self.event("scan", retry=retry)
        prev = self.park
        for pose in visits:
            self.travel(prev, pose, 75, 20)
            images = self.cameras("left_wrist", "right_wrist")
            self.views.extend(projectors(images,self.joints,self.arm))
            left,right = [reads(images[v]) for v in ("left_wrist","right_wrist")]
            for hits,(_,projection,_) in zip((left,right),self.views[-2:],strict=True):
                self.sightings.extend(locations(hits,projection,self.arm.wrist_intrinsics))
            pairs = []
            for i,j,gap in match_faces(left,right,images,self.arm,self.joints):
                x,y = left[i][1],right[j][1]
                if self.compatible(x,y):
                    self.remember(x,y)
                    pairs.append(dict(left=left[i][3].tolist(), right=right[j][3].tolist(), gap_m=gap))
            self.event("survey", left=[h[1] for h in left], right=[h[1] for h in right],
                       memory=self.memory.copy(),pairs=pairs)
            prev = pose
        self.travel(prev, self.park, 75, 20)

    def compatible(self, x, y):
        if x is None or y is None or x.isalpha() == y.isalpha():
            return False
        key, value = (x,y) if x.isalpha() else (y,x)
        return self.memory.get(key,value) == value

    def plan(self, missing):
        # The coverage control has the same budget, viewpoints and primitives.
        # It seeks new pairs but does not favor letters in this prompt.
        coverage = self.method == "coverage"
        faces = [f for i,f in self.board.items() if i not in SLOTS]
        faces.extend(blanks(self.rgb, self.k))
        options = []
        for f in faces:
            if any(level == f.level and glyph == f.glyph and np.linalg.norm(f.xy-xy)<.017
                   for xy,level,glyph in self.tried):
                continue
            hints = sorted(side_marks(f,self.views),key=lambda p:p[2]) if f.glyph=="?" else []
            seen = hints[0][1] if hints else f.glyph
            known_other = seen.isalpha() and (seen in self.memory if coverage else seen not in missing)
            if known_other and f.level==1:
                continue
            # A known target is most valuable, then an unidentified back.
            # Give credit for removing an upper layer and clearing neighbours.
            target = not coverage and seen in missing
            nearby = sum(.02<np.linalg.norm(g.xy-f.xy)<.058 for g in faces)
            distance = min((np.linalg.norm(f.xy-p) for ch,p in self.sightings
                            if ch in missing), default=np.inf)
            gain = (8. if target else 0. if known_other else 1. if seen!="?" else .6)
            gain += .48*(f.level-1) + .07*nearby
            if not coverage:
                gain += 2.5*max(0, 1-distance/.068)
            # Approach, close and lift, one or two views, exit, lower and park.
            ticks = 184 + 104*(2 if f.glyph == "?" else 1) + 104 + 114 + 88
            for left in (False,True):
                xy = f.xy-[0., BASE_SPACING if left else 0.]
                if np.linalg.norm(xy)>.35:
                    continue
                for turn in (0,1,-1,2):
                    if hints and (hints[0][0]-turn)%2:
                        continue  # leave the printed faces between the fingers
                    yaw = f.yaw + turn*np.pi/2
                    risk = clearance(self.rgb,self.k,f,yaw,faces)
                    score = gain/(ticks*(1+2*risk)) - .0001*np.linalg.norm(xy)
                    options.append(Choice(f,left,turn,float(score),risk,hints))
        for option in sorted(options,key=lambda o:-o.utility):
            f = option.face
            offset = np.array([0.,BASE_SPACING if option.left else 0.])
            try:
                way = list(self.arm.pinch(f.xy-offset,f.yaw+option.turn*np.pi/2,.03*(f.level-1)))
            except MotionError:
                continue
            return option,way
        raise MotionError("No untried reachable candidate")

    def destination(self, option):
        # Prefer a separated location on the outer edge. Fallback to the
        # source if there is no clear reachable place to park the cube.
        sites = BANK if option.left else BANK[self.free]
        for xy in sorted(sites, key=lambda p:p[1]):
            if option.left:
                xy = np.array([xy[0], BASE_SPACING-xy[1]])
            if np.linalg.norm(xy-option.face.xy)<.05:
                continue
            v,u = np.rint((xy-FRONT[:2])*self.k[0,0]/(FRONT[2]-.03)+self.k[[1,0],2]).astype(int)
            corridor = (-68,37) if option.left else (-36,68)
            crop = self.rgb[v-34:v+35,max(0,u+corridor[0]):u+corridor[1]]
            if not crop.size or np.mean(np.ptp(crop,axis=2)>30)>.04:
                continue
            try:
                local = xy-[0., BASE_SPACING if option.left else 0.]
                return xy,list(self.arm.pinch(local,np.pi if option.left else 0.))
            except MotionError:
                continue
        return None,None

    def presentation(self, option):
        if option.face.glyph == "?":
            poses = (LEFT_A, LEFT_B) if option.left else (SIDE_A, SIDE_B)
            return poses, []
        return (LEFT_BASE if option.left else np.r_[WATCH,SHOW],), [option.face.glyph]

    def front_after_release(self):
        return self.cameras("front")["front"]

    def resolve_pair(self,marks,views):
        return marks

    def resolve_single(self,option,marks,view,lift_joints):
        return marks

    def reinspect(self,option,marks,poses,views,lift,grip):
        return marks

    def probe(self, option, way):
        face, left = option.face, option.left
        dst, place = self.destination(option)
        self.tried.append((face.xy,face.level,face.glyph))
        self.event("probe", glyph=face.glyph, xy=face.xy.tolist(), level=face.level,
                   holder="left" if left else "right", turn=option.turn, risk=option.risk,
                   hints=list(option.hints), utility=option.utility,
                   dst=dst.tolist() if place else None)
        def pair(q):
            return np.r_[q,self.park[6:]] if left else np.r_[self.park[:6],q]

        def grip():
            return .09 < self.joints[5 if left else 11] < .50

        self.travel(self.park,pair(way[0].target),62,20)
        for w in way[1:]:
            self.move(pair(w.target),w.steps)
        if not grip():
            self.event("miss")
            self.move(pair(way[0].target),30)
            self.travel(pair(way[0].target),self.park,68,20)
            return
        self.inspections += 1
        lift_joints = self.joints.copy()
        view = "right_wrist" if left else "left_wrist"
        poses, marks = self.presentation(option)
        start = pair(way[-1].target)
        views = []
        for pose in poses:
            self.travel(start,pose,90,14)
            start = pose
            if not grip():
                break
            wrist = self.cameras(view)[view]
            if len(poses)==2:
                views.append((wrist,self.joints.copy(),left))
            mark = held_side(wrist)
            if mark and len(poses)==1 and not same_paint(self.rgb,self.k,face,wrist):
                self.event("mismatch", glyph=face.glyph, observed=mark)
                mark = None
            marks.append(mark)
            self.event("peek", observed=mark, view=view)
        if len(views)==2 and grip() and None in marks:
            marks = self.resolve_pair(marks,views)
        elif len(poses)==1 and len(marks)==2 and grip():
            marks = self.resolve_single(option,marks,(wrist,self.joints,left),lift_joints)
        if len(marks)==2 and None in marks and grip():
            marks = self.reinspect(option,marks,poses,views,lift_joints,grip)
        valid = (len(marks)==2 and grip() and self.compatible(*marks))
        if valid:
            self.remember(*marks)
            self.event("learned", glyph=marks[0], observed=marks[1], memory=self.memory.copy())
        else:
            self.event("uncertain", marks=marks)
        release = place if place else way
        self.travel(start,pair(release[-1].target),90,14)
        if grip():
            for w in (release[2],release[1],release[0]):
                self.move(pair(w.target),38)
            if place:
                self.moves += 1
                self.tried.append((dst,1,face.glyph))
        else:
            self.event("miss")
            self.move(pair(release[0].target),30)
        self.travel(pair(release[0].target),self.park,68,20)
        if dst is not None:
            rgb = self.front_after_release()
            v,u = np.rint((dst-FRONT[:2])*self.k[0,0]/(FRONT[2]-.03)+self.k[[1,0],2]).astype(int)
            occupied = np.ptp(rgb[v-14:v+15,u-14:u+15],axis=2)>28
            self.event("stage", occupied=bool(occupied.mean()>.30))
        return valid

    def solve(self, word):
        self.tried = []
        if self.word:
            self.scan(retry=True)
        self.word, self.expression, self.answer = word, "", ""
        self.event("prompt", word=word, known=self.memory.copy())
        for attempt in range(self.probes+1):
            missing = [c for c in dict.fromkeys(word) if c not in self.memory]
            if not missing:
                return super().solve(word, continuing=True)
            if attempt == self.probes:
                raise MotionError("Exploration limit")
            self.observe()
            choice, way = self.plan(missing)
            self.probe(choice,way)
            if any(c not in self.memory for c in word) and attempt+1 < self.probes:
                self.scan(retry=True)
