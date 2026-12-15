"""Shorter simulated transitions between RGB observations and approaches."""
import numpy as np

from .bench import BASE_SPACING
from .retry import Retry


def ready_pose(home):
    # Stay outside the table image while reducing the next shoulder sweep.
    ready = home.copy()
    ready[[0,6]] = [-.56,.56]
    ready[[5,11]] = .65
    return ready


def clear_transit(arm,start,end,faces=()):
    """Conservative sampled tip/wrist test, not a whole-arm collision proof."""
    towers = [f for f in faces if f.level>1]
    for q in np.linspace(start,end,11):
        centers = []
        for offset,y in ((0,BASE_SPACING),(6,0.)):
            tip = arm._tip_transform(q[offset:offset+5])
            grip = tip[:3,3]+[0.,y,0.]
            wrist = grip-.075*tip[:3,2]
            if grip[2]<.067:
                return False
            if any(grip[2]<.030*f.level+.030 and np.linalg.norm(grip[:2]-f.xy)<.052
                   for f in towers):
                return False
            centers.append(np.stack((grip,wrist)))
        distances = centers[0][:,None]-centers[1][None,:]
        if np.min(np.linalg.norm(distances,axis=2))<.112:
            return False
    return True


class Compact(Retry):
    """Leave a survey directly when the next motion clears both hands.

    Surveying doesn't change the pile. Keep the last unobscured front image
    until a manipulation, a fresh observation, or a push requires a retreat.
    """
    short_transits = True

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # self.command remains the actual initial target from the runner.
        if self.short_transits:
            self.park = ready_pose(self.park)
        self.in_survey = False
        self.deferred = False

    def look(self,index):
        self.in_survey = index<len(self.views)
        try:
            super().look(index)
        finally:
            self.in_survey = False

    def finish_survey(self):
        if self.deferred:
            self.deferred = False
            super().travel(self.command,self.park,75,20)

    def observe(self):
        self.finish_survey()
        super().observe()

    def execute(self,p,way):
        if p.action=="nudge":
            self.finish_survey()
        return super().execute(p,way)

    def travel(self,src,dst,n,settle):
        if not self.short_transits:
            return super().travel(src,dst,n,settle)
        if self.in_survey and np.array_equal(dst,self.park):
            self.deferred = True
            return
        if self.deferred:
            if clear_transit(self.arm,self.command,dst,self.faces):
                self.deferred = False
                def duration(a,b):
                    ticks = np.max(np.abs(a-b)/self.rate)
                    return max(23,int(np.ceil(self.travel_margin*ticks))+1)+self.travel_hold
                estimate = (duration(self.command,self.park)+duration(self.park,dst)
                            -duration(self.command,dst))
                self.event("direct",survey=self.in_survey,bypassed_ticks=estimate)
            else:
                self.finish_survey()
        # A new view can start in the previous view, or in the original
        # reset pose. Always interpolate from the last commanded position.
        super().travel(self.command,dst,n,settle)
