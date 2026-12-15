"""Development controller connecting overhead and held readings in the jaw frame."""
import numpy as np

from track1.spell.paint import FACE_GRID
from .bench import FRONT
from .digit_policy import Digits
from .explore import Explorer
from .explore_vision import same_paint
from .geometry import decode
from .oriented import oriented_patch, resolve


def overhead_patch(face,rgb,k,gripper_rotation):
    """Express each candidate top's print direction in the lifting hand."""
    scale = k[0,0]/(FRONT[2]-.03*face.level)
    vu = k[[1,0],2]+(face.xy-FRONT[:2])*scale
    angles = face.yaw+np.arange(4)*np.pi/2
    c,s = np.cos(angles),np.sin(angles)
    axes = np.stack([np.stack([c,-s],1),np.stack([s,c],1)],1)
    grid = vu[None,:,None]+scale*(axes@FACE_GRID)
    v,u = np.floor(grid).astype(int).transpose(1,0,2)
    if v.min()<0 or u.min()<0 or v.max()>=rgb.shape[0] or u.max()>=rgb.shape[1]:
        return None
    names,cost = decode(rgb[v,u].min(axis=2))
    directions = np.column_stack([c,s,np.zeros(4)])@gripper_rotation
    return names,cost,directions


class Registered(Digits):
    keep_ambiguous = True

    def compatible(self,x,y):
        return "69" not in (x,y) and super().compatible(x,y)

    def presentation(self,option):
        # A previous side letter has no orientation attached. Capture both
        # views on a retry instead of getting stuck with the same hint.
        node = next(t for f,t in zip(self.faces,self.tracker.current,strict=True)
                    if f is option.face)
        if option.face.glyph=="?" and node.letter and node.letter not in self.memory:
            return Explorer.presentation(self,option)
        return super().presentation(option)

    def resolve_single(self,option,marks,view,lift_joints):
        face = option.face
        candidate = face.glyph=="69"
        if not candidate and (not face.glyph.isalpha() or marks[1] is not None):
            return marks
        wrist,_,left = view
        # Reject ambiguous top strings before they can reach the pair memory.
        fallback = [None,marks[1]] if candidate else marks
        letter = marks[1] if candidate else face.glyph
        if not letter or not letter.isalpha() or not same_paint(self.rgb,self.k,face,wrist):
            return fallback
        hand = lift_joints[:5] if left else lift_joints[6:11]
        rotation = self.arm._tip_transform(hand)[:3,:3]
        top = overhead_patch(face,self.rgb,self.k,rotation)
        held = oriented_patch(self.arm,view)
        digit = resolve(letter,held,top) if candidate else resolve(letter,top,held)
        if digit is None:
            return fallback
        return [digit,letter] if candidate else [letter,digit]
