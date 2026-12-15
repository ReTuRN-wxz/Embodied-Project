"""Physical reorientation and relay primitives for the active policy.

All sites are absolute metres from the right robot. The field of view must
cover both sites. The calibration and fixed paths are simulation defaults.
"""
from collections import Counter

import numpy as np

from . import calculate
from .bench import BASE_SPACING
from .active import Active, QUARTER, for_arm
from .explore import clearance
from .session_plan import HiddenDigit, SITES, SLOTS, arrange_digits, uncover
from .motion import MotionError, reach

RELAY = np.array([.105,.178])
TURN_SITE = np.array([.349,.018])



class PhysicalActive(Active):
    """Motion interface for turning a side mark up with RGB re-observation."""

    def relay(self, f, side):
        # Put the desired side along +x, allowing a consistent second grasp
        # from the right. Use the nearer arm and its inward-facing jaw first.
        if not self.site_clear(RELAY):
            raise MotionError("Relay site occupied")
        near_left = bool(f.xy[1]>BASE_SPACING/2)
        for left in (near_left,not near_left):
            for offset in ((2,0) if left else (0,2)):
                try:
                    turn = (side+offset)%4
                    way = reach(self.arm,for_arm(f.xy,left),f.yaw+turn*QUARTER,.03*(f.level-1))
                    dest = list(self.arm.pinch(for_arm(RELAY,left),offset*QUARTER))
                except MotionError:
                    continue
                if not self.transfer(f,left,way,dest,RELAY,"relay"):
                    raise MotionError("Empty relay grip")
                self.refresh()
                return self.at_site(RELAY)
        raise MotionError("No relay approach")

    def roll(self, f, side):
        """Present the selected vertical face upwards in the turning area."""
        axis = np.array([0.,1.,0.])
        way = reach(self.arm,f.xy,f.yaw+side*QUARTER,.03*(f.level-1))
        q = way[-1].target[:5]
        path = []
        for x,z,angle in ((.23,.10,25),(.279,.10,50),(.345,.10,68),(.345,.031,68)):
            q,err = self.arm._solve([x,0.,z],q,angle,axis)
            if err > (.004 if z<.05 else .01):
                raise MotionError("Unreachable turn")
            path.append(np.r_[self.park[:6],q,0.])
        self.event("turn",glyph=f.glyph,xy=f.xy.tolist(),side=side)
        for w in way:
            self.move(np.r_[self.park[:6],w.target],w.steps)
        if not .09 < self.joints[11] < .50:
            self.move(np.r_[self.park[:6],way[0].target],32)
            self.move(self.park,80)
            self.event("miss")
            return False
        for target in path:
            self.move(target,36)
        for target in (path[-1],path[-2]):
            self.move(np.r_[target[:-1],.64],48)
        self.move(np.r_[self.park[:6],way[0].target],52)
        self.move(self.park,80)
        self.moves += 1
        return True

    def turn_up(self, f, side):
        if not self.site_clear(TURN_SITE) and np.linalg.norm(f.xy-TURN_SITE)>.016:
            raise MotionError("Turn site occupied")
        try:
            list(self.arm.pinch(f.xy,f.yaw+side*QUARTER,.03*(f.level-1)))
        except MotionError:
            f = self.relay(f,side)
            side = 0
        if not self.roll(f,side):
            raise MotionError("Empty turning grip")
        self.refresh()
        return self.at_site(TURN_SITE)

    def at_site(self, xy):
        hits = [f for f in self.faces if np.linalg.norm(f.xy-xy)<.016]
        if len(hits)!=1 or hits[0].level!=1:
            raise MotionError("No unique block at work site")
        return hits[0]

    def source_candidates(self, missing):
        # Prefer a visible side digit. If only a letter is legible we can
        # turn its reverse up and read the result, even with an empty memory.
        choices = []
        for i,(f,t) in enumerate(self.previous):
            if f.glyph == "?":
                marks = sorted(t.hints,key=lambda h:h[2])
                for side,ch,cost in marks:
                    if ch in missing or self.memory.get(ch) in missing:
                        turn = (side+2)%4 if ch.isalpha() else side
                        choices.append((0,cost,i,turn))
                    elif (ch.isalpha() and ch not in self.memory
                          and all(mark.isalpha() for mark in t.marks)):
                        choices.append((2,np.linalg.norm(f.xy-TURN_SITE)+cost,i,(side+2)%4))
            elif f.glyph.isalpha() and f.glyph in self.memory and self.memory[f.glyph] in missing:
                choices.append((1,np.linalg.norm(f.xy-TURN_SITE),i,0))
        return sorted(choices)

    def expose_digit(self, missing):
        choices = self.source_candidates(missing)
        if not choices:
            return False
        _,_,i,side = choices[0]
        f = self.faces[i]
        evidence = self.tracks[i]
        letter = f.glyph if f.glyph.isalpha() else next(
            (ch for s,ch,_ in evidence.hints if ch.isalpha() and (s-side)%4==2),None)
        result = self.turn_up(f,side)
        if f.glyph.isalpha() and result.glyph == "?":
            # A letter-up cube needs two quarter turns to expose the bottom.
            if not self.roll(result,0):
                raise MotionError("Empty second turning grip")
            self.refresh()
            result = self.at_site(TURN_SITE)
        if letter and self.compatible(letter,result.glyph) and result.glyph!="?":
            self.remember(letter,result.glyph)
            self.event("learned",glyph=letter,observed=result.glyph,memory=self.memory.copy())
        if result.glyph not in missing:
            self.park_block(result)
        return True

    def park_block(self, f):
        # A digit slot needs a 30 mm exclusion zone even if the offending
        # cube was too far from the centre to be classified as a slot item.
        sites = [*self.stages(False), RELAY, np.array([.108,.112]), np.array([.115,.052])]
        for xy in sites:
            if np.linalg.norm(f.xy-xy)<.05 or not self.site_clear(xy):
                continue
            turns = sorted(range(4),key=lambda t: clearance(
                self.rgb,self.k,f,f.yaw+t*QUARTER,self.faces))
            for turn in turns:
                try:
                    way = reach(self.arm,f.xy,f.yaw+turn*QUARTER,.03*(f.level-1))
                    dest = list(self.arm.pinch(xy))
                except MotionError:
                    continue
                if not self.transfer(f,False,way,dest,xy,"clear"):
                    raise MotionError("Empty clearing grip")
                self.refresh()
                if any(np.linalg.norm(g.xy-f.xy)<.014 and g.glyph==f.glyph for g in self.faces):
                    raise MotionError("Clearance failed RGB check")
                return
        raise MotionError("No clear parking site")

    def place_digit(self, src, dst, reason):
        f = self.board[src]
        if dst in SLOTS:
            for g in self.faces:
                if g is not f and np.max(np.abs(g.xy-SITES[dst])) < .032:
                    self.park_block(g)
                    return
        # Rotation is relative to the source jaws. Match it at release to
        # cancel the observed print rotation without changing which face is up.
        choices = []
        for turn in range(4):
            pickup = f.yaw+turn*QUARTER
            drop = ((turn-f.spin)%4)*QUARTER if dst in SLOTS else 0.
            risk = clearance(self.rgb,self.k,f,pickup,self.faces)
            choices.append((risk+.1*(drop!=0.),turn,pickup,drop))
        for _,turn,pickup,drop in sorted(choices):
            try:
                way = reach(self.arm,f.xy,pickup,.03*(f.level-1))
                dest = list(self.arm.pinch(SITES[dst],drop))
            except MotionError:
                continue
            if not self.transfer(f,False,way,dest,dst,reason):
                raise MotionError("Empty answer grip")
            self.refresh()
            if dst not in self.board or self.board[dst].glyph != f.glyph:
                raise MotionError("Transfer failed RGB check")
            return
        raise MotionError("No reachable digit orientation")

    def report_answer(self):
        self.expression = "".join(self.memory[c] for c in self.word)
        self.answer = calculate(self.expression)
        if not self.answer.isdecimal() or len(self.answer)>len(SLOTS):
            raise MotionError("Answer outside display")
        self.event("solve",expression=self.expression,answer=self.answer)
        for _ in range(24):
            usable = {i:f for i,f in self.board.items() if i in SLOTS or f.glyph.isdigit()}
            try:
                move = arrange_digits(usable,self.free,self.answer)
            except HiddenDigit:
                missing = Counter(self.answer)-Counter(f.glyph for f in usable.values())
                if self.free and any(f.level>1 and f.glyph.isdigit() for f in usable.values()):
                    move = uncover(self.board,self.free,self.answer,self.reachable)
                    self.place_digit(*move,"uncover")
                    continue
                if self.expose_digit(missing):
                    continue
                move = uncover(self.board,self.free,self.answer,self.reachable)
                self.place_digit(*move,"uncover")
                continue
            except MotionError:
                # A blocked slot can be cleared to an off-grid work site.
                stuck = next((i for j,i in enumerate(SLOTS) if i in self.board
                              and self.board[i].glyph!=self.answer[j:j+1]),None)
                if stuck is None:
                    raise
                self.park_block(self.board[stuck])
                continue
            if move is None:
                return
            self.place_digit(*move,"place" if move[1] in SLOTS else "clear")
        raise MotionError("Answer move limit")
