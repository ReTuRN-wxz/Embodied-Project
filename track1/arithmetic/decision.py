"""One-step search over estimated visibility, accessibility and time.

This module has no simulator, alphabet key or environment dependency.
Coordinates are in metres relative to the right base. Heading zero closes
along y. A face index refers only to the current observation.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Timings:
    """Estimated execution costs in control ticks, replaceable for a new rig."""
    view: int = 190
    inspect: int = 594
    both: int = 698
    transfer: int = 445


@dataclass
class Evidence:
    hints: list = field(default_factory=list)  # (quarter turn, print, template error)
    covered: set = field(default_factory=set)  # (camera pose, visible side)
    attempts: set = field(default_factory=set)  # (left, quarter turn)
    inspected: bool = False
    votes: list = field(default_factory=list)

    @property
    def axis(self):
        if self.hints:
            return min(self.hints,key=lambda h:h[2])[0]%2
        tally = self.votes.count(0)-self.votes.count(1)
        return int(tally<0) if tally else None

    @property
    def marks(self):
        return {mark for _, mark, _ in self.hints}

    def pair(self):
        # Require unique opposite prints. Differing cached views never vote
        # through a contradiction. Angles are relative to the tracked top.
        letters = {ch for ch in self.marks if ch.isalpha()}
        symbols = self.marks - letters
        if len(letters) != 1 or len(symbols) != 1:
            return None
        for i, x, cost in self.hints:
            for j, y, other in self.hints:
                if ((i-j) % 4 == 2 and x.isalpha() != y.isalpha()
                        and max(cost, other) < .14):
                    return next(iter(letters)), next(iter(symbols))
        return None


@dataclass(frozen=True)
class Option:
    action: str
    index: int
    gain: float
    risk: float
    ticks: int
    left: bool = False
    turn: int = 0
    exposes: tuple = ()

    @property
    def score(self):
        return self.gain / (self.ticks * (1 + 2*self.risk))

    def log(self):
        return dict(kind=self.action, index=self.index, gain=round(float(self.gain), 4),
                    ticks=self.ticks, risk=round(float(self.risk), 4),
                    score=round(float(self.score), 7), exposes=list(self.exposes))


def visibility(faces, cameras):
    """Predict printable side visibility by projection and a centre-ray test."""
    sides = {}
    if not faces:
        return sides
    centers = np.array([np.r_[f.xy, .03*f.level-.015] for f in faces])
    for i, f in enumerate(faces):
        if f.glyph != "?":
            continue
        for turn in range(4):
            yaw = f.yaw + turn*np.pi/2
            normal = np.array([np.cos(yaw), np.sin(yaw), 0.])
            origin = centers[i] + .015*normal
            for _, projection, eye in cameras:
                ray = eye-origin
                incidence = normal @ ray / np.linalg.norm(ray)
                if incidence < .32:
                    continue
                u,v,z = projection @ np.r_[origin, 1.]
                if z <= 0 or not (18 < u/z < 622 and 18 < v/z < 462):
                    continue
                along = (centers-origin) @ ray / (ray @ ray)
                gap = np.linalg.norm(centers-origin-along[:,None]*ray, axis=1)
                if np.any((along>0) & (along<1) & (gap<.017)):
                    continue
                key = (i,turn)
                sides[key] = max(sides.get(key,0.),float(incidence))
    return sides


def view_option(view, visible, tracks, missing, costs):
    """Unseen side coverage is useful, especially opposite an observed target."""
    gain = 0.
    for (i,side), quality in visible.items():
        track = tracks[i]
        if (view,side) in track.covered or track.inspected:
            continue
        if any(s == side for s,_,_ in track.hints):
            continue
        if any(ch.isalpha() and ch not in missing for ch in track.marks):
            continue
        opposite = {ch for s,ch,_ in track.hints if (s-side)%4 == 2}
        weight = 3. if opposite & missing else .48 if opposite else .23
        previous = sum(s == side for _,s in track.covered)
        gain += weight * quality / (1 + previous)
    return Option("view", view, gain, 0., costs.view)


def blockers(faces, target, turns):
    """Which objects would free a closing corridor if moved individually?"""
    f = faces[target]
    counts = {}
    for turn in turns:
        yaw = f.yaw + turn*np.pi/2
        axis = np.array([-np.sin(yaw),np.cos(yaw)])
        hits = []
        for j, other in enumerate(faces):
            delta = other.xy-f.xy
            if (j != target and other.level >= f.level
                    and abs(delta @ [axis[1],-axis[0]]) < .028
                    and -.044 < delta @ axis < .060):
                hits.append(j)
        if not hits:
            return {}
        for j in hits:
            counts[j] = max(counts.get(j,0.), 1/len(hits))
    return counts


def grasp_turns(track):
    # Leave the printed sides between the fingers for the observing camera.
    if track.axis is not None:
        return [track.axis,track.axis+2]
    return range(4)


def manipulations(faces, tracks, missing, sightings, risks, can_stage, costs):
    """Rank a direct inspection against clearing a specific target approach."""
    reveals = [{} for _ in faces]
    for i,(f,t) in enumerate(zip(faces,tracks)):
        if f.glyph in missing or t.marks & missing:
            for j, weight in blockers(faces,i,grasp_turns(t)).items():
                reveals[j][i] = weight
    for i,(f,t) in enumerate(zip(faces,tracks)):
        known = t.marks | {f.glyph}
        direct = bool(known & missing)
        unknown = not any(x.isalpha() for x in known) and not t.inspected
        distance = min((np.linalg.norm(f.xy-xy) for ch,xy in sightings
                        if ch in missing), default=np.inf)
        proximity = max(0., 1-distance/.063)
        access = 4.5*sum(reveals[i].values()) + .8*(f.level-1) + 2.*proximity
        if not direct and not unknown and not access:
            continue
        for left in (False,True):
            reward = access if can_stage[left] else 0.
            for turn in grasp_turns(t):
                if (left,turn) in t.attempts:
                    continue
                risk = risks[i,turn] + .15*len(t.attempts)
                if direct or unknown:
                    # Bounded prior on an unlabelled reverse. It decreases as
                    # the requested set shrinks, without knowing the key.
                    info = 8. if direct else .45 + .18*len(missing)
                    if f.glyph == "?" and not t.hints:
                        info *= .65
                    yield Option("inspect", i, info+reward, risk,
                                 costs.both if f.glyph=="?" else costs.inspect,
                                 left, turn, tuple(reveals[i]))
                if reward and not direct and (not unknown or reveals[i]):
                    yield Option("uncover", i, reward, risk, costs.transfer, left, turn, tuple(reveals[i]))
