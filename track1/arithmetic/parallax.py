"""Choose a pinch axis from grazing side observations in the front image."""
import numpy as np

from .bench import FRONT
from .decision import Evidence
from .geometry import side_observations
from .tempo import Tempo


class Parallax(Tempo):
    def refresh(self):
        super().refresh()
        extrinsic = np.array([[0,1,0,-FRONT[1]],[1,0,0,-FRONT[0]],[0,0,-1,FRONT[2]]])
        cameras = [(self.rgb,self.k@extrinsic,FRONT)]
        for face,track in self.previous:
            if (face.glyph!="?" or track.axis is not None or track.inspected
                    or face.xy[0]<.109):
                continue
            hints,votes = side_observations(face,cameras,self.rgb,self.k,incidence=.12)
            axis = Evidence(hints=hints,votes=votes).axis
            if axis is not None:
                # A narrow sliver of ink can guide a grip. Retain no decoded
                # characters from this highly oblique image.
                track.votes.append(axis)
