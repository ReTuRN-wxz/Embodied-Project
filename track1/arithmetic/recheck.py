"""Move only the observing wrist before releasing an inconclusively read block."""
from collections import Counter
import numpy as np

from .compact import Compact
from .explore_vision import held_side, same_paint
from .oriented import oriented_patch, resolve
from .registered import overhead_patch


def offset_view(pose,left,turn):
    """A small roll at the observing wrist, with room at the joint limits."""
    q = np.array(pose,copy=True)
    i = 10 if left else 4
    direction = -1 if pose[i]>0 else 1
    q[i] += direction*(.135 if turn else .065)
    return q


class Recheck(Compact):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.extra_reads = 0

    def reinspect(self,option,marks,poses,views,lift,grip):
        face = option.face
        # No orientation to preserve if the jaws cover both printed faces.
        if marks.count(None)!=1 or self.extra_reads>=18:
            return marks
        left = option.left
        name = "right_wrist" if left else "left_wrist"
        missing = marks.index(None)
        known = marks[1-missing]
        if len(poses)==1 and face.glyph=="?":
            # One side came from a survey. Obtain both directions in-hand
            # on a subsequent attempt if the other face remains ambiguous.
            return marks
        if len(poses)==1:
            hand = lift[:5] if left else lift[6:11]
            rotation = self.arm._tip_transform(hand)[:3,:3]
            top = overhead_patch(face,self.rgb,self.k,rotation)
        else:
            top = None
        # If the first side was ambiguous, return along the already executed
        # presentation path. Leave the holder still for each additional read.
        index = 0 if len(poses)==1 else missing
        pose = poses[index]
        if index!=len(poses)-1:
            self.travel(poses[-1],pose,90,14)
        if not grip():
            if index!=len(poses)-1:
                self.travel(pose,poses[-1],90,14)
            return marks
        answers = Counter()
        for turn in range(2):
            if self.extra_reads>=18:
                break
            self.move(offset_view(pose,left,turn),13)
            if not grip():
                break
            im = self.cameras(name)[name]
            self.extra_reads += 1
            reading = held_side(im)
            view = (im,self.joints.copy(),left)
            if len(poses)==1 and not same_paint(self.rgb,self.k,face,im):
                continue
            if known.isalpha():
                other = top if len(poses)==1 else oriented_patch(self.arm,views[1-index])
                new = oriented_patch(self.arm,view)
                # A weak but repeatable direction may resolve a near-symmetric
                # glyph. Both perturbed readings must agree before acceptance.
                if missing==0 and len(poses)==1:
                    # The ambiguous digit is on top. Reobserve the letter.
                    if reading!=known:
                        continue
                    reading = resolve(known,new,top,margin=.025)
                elif reading is None:
                    reading = resolve(known,other,new,margin=.025)
            if reading and self.compatible(known,reading):
                answers[reading] += 1
        self.move(pose,13)
        if index!=len(poses)-1:
            self.travel(pose,poses[-1],90,14)
        mark = next((ch for ch,n in answers.items() if n>=2),None)
        self.event("recheck",observed=mark,view=name)
        if mark is not None and grip():
            marks = marks.copy()
            marks[missing] = mark
        return marks
