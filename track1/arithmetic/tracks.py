"""Short-term spatial tracks. No simulator identities are used in matching."""
from dataclasses import dataclass, field
import numpy as np

from .bench import FRONT


def swatch(front, k, face):
    """Unit chromaticity of the top paint, ignoring white print and table."""
    v,u = np.rint((face.xy-FRONT[:2])*k[0,0]/(FRONT[2]-.03*face.level)
                  + k[[1,0],2]).astype(int)
    crop = front[max(0,v-15):v+16,max(0,u-15):u+16]
    colored = crop[np.ptp(crop,axis=2)>34]
    if len(colored)<70:
        return None
    hue = np.median(colored,axis=0)
    return hue/np.linalg.norm(hue)


@dataclass
class Trace:
    point: np.ndarray
    color: np.ndarray
    level: int
    done: bool = False
    axis: float | None = None
    failures: list = field(default_factory=list)
    age: int = 0
    staged: bool = False
    letter: str | None = None


class Tracker:
    """Associate one detection per predicted location by color and proximity.

    A match may discourage another attempt or suggest a different approach.
    No stored color or location is allowed to create a character observation.
    """
    def __init__(self):
        self.nodes = []
        self.current = []

    def match_radius(self,node):
        return .029 if node.staged else .016

    def associate(self, front, k, faces):
        hues = [swatch(front,k,f) for f in faces]
        matches = []
        for j,node in enumerate(self.nodes):
            node.age += 1
            for i,(f,hue) in enumerate(zip(faces,hues)):
                if hue is None or node.color is None:
                    continue
                delta = np.linalg.norm(hue-node.color)
                dist = np.linalg.norm(node.point-f.xy)
                if delta>.085 or dist>self.match_radius(node):
                    continue
                if f.level!=node.level and not node.staged:
                    continue
                matches.append((float(dist+.04*delta+.001*node.age),i,j))
        self.current = [None]*len(faces)
        for _,i,j in sorted(matches):
            node = self.nodes[j]
            if self.current[i] is not None or not node.age:
                continue
            node.age = 0
            node.staged = False
            node.point = faces[i].xy
            node.level = faces[i].level
            self.current[i] = node
        for i,f in enumerate(faces):
            if self.current[i] is None:
                self.current[i] = Trace(f.xy,hues[i],f.level)
                self.nodes.append(self.current[i])
        self.nodes = [n for n in self.nodes if n.age<=3]

    def update(self,index,angle,stage,marks,learned,miss):
        node = self.current[index]
        node.done |= bool(learned)
        if miss and not learned:
            node.failures.append(angle)
        if stage is not None:
            node.point = stage
            node.level = 1
            node.staged = True
            node.failures.clear()
            angle = 0.
        if len(marks)==2:
            node.axis = angle if any(marks) else angle+np.pi/2

    def invalidate(self,origin,radius):
        self.nodes = [n for n in self.nodes if np.linalg.norm(n.point-origin)>radius]
