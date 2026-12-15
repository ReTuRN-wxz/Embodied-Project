"""Four-digit answers from observed pairs only. No inventory or word-list lookup."""
import cv2
import numpy as np

from .catalogue import Catalogue
from .oriented import Oriented


def normalize_table(rgb):
    """Estimate a global exposure ratio from the simulated neutral tabletop.

    The nominal green channel is 208 in the saved front calibration images.
    A real setup needs an independent neutral reference for each camera.
    Abstain if there is too little consistent, unsaturated background.
    """
    sample = rgb[::4,::4]
    green = sample[:,:,1]
    neutral = green[(np.ptp(sample,axis=2)<15) & (green>100) & (green<249)]
    if neutral.size<.25*green.size:
        return rgb
    level = float(np.median(neutral))
    if np.mean(np.abs(neutral.astype(float)-level)<6)<.70 or level==208:
        return rgb
    return cv2.convertScaleAbs(rgb,alpha=208./level)


class Digits(Oriented):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        cameras = self.cameras

        def normalized(*views):
            images = cameras(*views)
            if "front" in images:
                images = dict(images,front=normalize_table(images["front"]))
            return images

        self.cameras = normalized

    def refresh(self):
        super().refresh()
        for face,track in self.previous:
            # A visible operator rules out this candidate for the digit task.
            # It may still be useful to relocate it to free a blocked grip.
            if any(not ch.isalnum() for ch in (track.marks | {face.glyph}) - {"?"}):
                track.inspected = True

    def report_answer(self):
        self.answer = self.expression = "".join(self.memory[k] for k in self.word)
        self.event("solve",expression=self.expression,answer=self.answer)


class Inventory(Catalogue,Digits):
    """Use identical observations and primitives with catalogue-wide priorities."""
