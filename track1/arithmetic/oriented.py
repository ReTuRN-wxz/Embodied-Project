"""Optional 6/9 recovery using opposite faces read during a single grasp."""
import numpy as np

from .access import Access
from .explore_vision import held_patches
from .geometry import decode


def oriented_patch(arm,view):
    image,joints,left = view
    patches = list(held_patches(image))
    if len(patches)!=1:
        return None
    _,pixels = patches[0]
    # A grasp can tilt the block. Fit small registration errors before
    # testing the confidence threshold, without changing the square's axes.
    center = pixels[12,12]
    samples = []
    for scale in (.96,1.,1.04):
        for du in (-2,0,2):
            for dv in (-2,0,2):
                uv = center+scale*(pixels-center)+[du,dv]
                u,v = np.rint(uv).astype(int).transpose(2,0,1)
                if u.min()<0 or v.min()<0 or u.max()>=image.shape[1] or v.max()>=image.shape[0]:
                    continue
                samples.append(image[v,u].min(axis=2))
    if not samples:
        return None
    signals = np.stack([np.rot90(samples,i,axes=(1,2)) for i in range(4)])
    names,cost = decode(signals)
    cost = cost.reshape(4,len(samples),-1).min(axis=1)
    hold,observe = (joints[:5],joints[6:11]) if left else (joints[6:11],joints[:5])
    # Rotate the estimated print-down direction from the observing wrist
    # into the holding gripper frame. The fixed base rotations are identical.
    camera = arm.wrist_from_tip[:,:3] @ arm._tip_transform(observe)[:3,:3].T
    to_hand = arm._tip_transform(hold)[:3,:3].T @ camera.T
    axes = []
    for turn in range(4):
        grid = np.rot90(pixels,turn)
        du,dv = (grid[-1,12]-grid[0,12])/arm.wrist_intrinsics[[0,1],[0,1]]
        direction = to_hand @ [du,dv,0.]
        axes.append(direction/np.linalg.norm(direction))
    return names,cost,np.array(axes)


def resolve(letter,a,b,*,margin=.10):
    """Use an unambiguous letter axis only to break a 6 versus 9 tie."""
    if a is None or b is None:
        return None
    names,cost,axes = a
    scores = cost[:,names.index(letter)]
    i = scores.argmin()
    if (scores[i]>.18 or scores[i]>cost.min()+.001
            or np.partition(scores,1)[1]-scores[i]<margin):
        return None
    names,cost,axes2 = b
    first,second,other = cost.min(axis=0).argsort()[:3]
    if {names[first],names[second]}!={"6","9"}:
        return None
    if cost[:,other].min()-cost[:,second].min()<.025:
        return None
    # The simulator reverses both UV coordinates on the rear face. Hence
    # printed down on the rear must oppose printed down on the front.
    choices = []
    for j in (first,second):
        k = cost[:,j].argmin()
        if cost[k,j]<.18 and axes[i]@axes2[k]<-.90:
            choices.append(names[j])
    return choices[0] if len(choices)==1 else None


class Oriented(Access):
    def resolve_pair(self,marks,views):
        if marks.count(None)!=1:
            return marks
        i = marks.index(None)
        letter = marks[1-i]
        if not letter.isalpha():
            return marks
        digit = resolve(letter,oriented_patch(self.arm,views[1-i]),
                        oriented_patch(self.arm,views[i]))
        if digit is None:
            return marks
        result = marks.copy()
        result[i] = digit
        return result
