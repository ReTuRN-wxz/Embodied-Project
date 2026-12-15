"""Short simulation-only clearing motions for partially observed upper surfaces."""
import cv2
import numpy as np

from track1.arm_spec import HOME
from .adaptive import Adaptive
from .bench import BASE_SPACING, FRONT
from .decision import Option
from .session_policy import Controller


def proposals(rgb,k,faces):
    # Estimate residual chromatic surfaces unexplained by a level face.
    mask=(np.ptp(rgb,axis=2)>30).astype('uint8')
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(mask,contours,-1,1,-1)
    occupied=mask.copy()
    for f in faces:
        center=(f.xy-FRONT[:2])*k[0,0]/(FRONT[2]-.03*f.level)+k[[1,0],2]
        size=.034*k[0,0]/(FRONT[2]-.03*f.level)
        quad=cv2.boxPoints((tuple(center[::-1]),(size,size),float(-np.degrees(f.yaw))))
        cv2.fillConvexPoly(mask,np.int32(quad),0)
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    peaks=np.argwhere((dist>=13)&(dist==cv2.dilate(dist,np.ones((43,43),np.uint8))))
    used=[]
    for v,u in sorted(peaks,key=lambda vu:-dist[tuple(vu)]):
        xy=FRONT[:2]+(np.array([v,u])-k[[1,0],2])*(FRONT[2]-.060)/k[0,0]
        if not .125<xy[0]<.36 or not .050<xy[1]<.31:
            continue
        if min((np.linalg.norm(xy-p) for p in used),default=1.)<.024:
            continue
        used.append(xy)
        yield xy,float(dist[v,u]),occupied

def rank_pushes(rgb,k,faces):
    candidates=[]
    for xy,radius,occupied in proposals(rgb,k,faces):
        def fill(p):
            v,u=np.rint((p-FRONT[:2])*k[0,0]/(FRONT[2]-.03)+k[[1,0],2]).astype(int)
            patch=occupied[max(0,v-25):v+25,max(0,u-25):u+25]
            return patch.mean() if patch.size else 1.
        for d in (np.array([-1.,0.]),np.array([0.,1.]),np.array([0.,-1.])):
            end=xy+.053*d
            if not .106<end[0]<.314 or not .025<end[1]<.333:continue
            score=min(1.35,radius/22)-.65*fill(end)-.25*fill(xy-.041*d)
            for left in (False,True):
                dist=np.linalg.norm(xy-[0.,BASE_SPACING if left else 0.])
                if dist<.35:
                    candidates.append((score-.8*max(0.,dist-.25),xy,d,left))
    return sorted(candidates,key=lambda c:-c[0])

def build_push(arm,xy,d,left,height=.045):
    local=xy-[0.,BASE_SPACING if left else 0.]
    along=np.r_[d,0.]
    for axis in (np.array([0.,1.,0.]),np.array([0.,-1.,0.]),np.array([1.,0.,0.])):
        q=HOME[:5]
        path=[]
        for offset,z in ((-.030,.117),(-.030,height),(0.,height),(.028,height),(.028,.117)):
            point=np.r_[local,z]-.008*axis+offset*along
            q,err=arm._solve(point,q,0,axis)
            if err>(.013 if z>.10 else .004):break
            path.append(np.r_[q,0.])
        if len(path)==5:return path
    return None


class Selective(Adaptive):
    """Allow a bounded nudge when inspection alone cannot reach the next face."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cleared = []
        self.failed = []

    def rank(self, options):
        prioritized = super().rank(options)
        self.paths = []
        missing = set(self.word)-self.memory.keys()
        if len(self.cleared)<4:
            for quality,xy,d,left in rank_pushes(self.rgb,self.k,self.faces):
                # A letter seen from the wrist but absent in the top map is
                # weak evidence for where to uncover. Clearance is geometric.
                distance = min((np.linalg.norm(xy-p) for ch,p in self.sightings
                                if ch in missing),default=np.inf)
                if quality<.23 or any(np.linalg.norm(xy-p)<.048 for p in self.cleared):
                    continue
                if any(f.glyph in missing and np.linalg.norm(xy-f.xy)<.04 for f in self.faces):
                    continue
                access = max(0.,1.-distance/.075)
                # A neighbour we have failed to grip may still be stuck.
                stuck = any(np.linalg.norm(xy-p)<.042 for p in self.failed)
                gain = .9*quality+1.8*access+.3*stuck
                option = Option("nudge",len(self.paths),gain,.17,300,left)
                self.paths.append((xy,d))
                prioritized.append(option)
        return sorted(prioritized,key=lambda p:-p.score)

    def extra_path(self,p):
        xy,d = self.paths[p.index]
        return build_push(self.arm,xy,d,p.left)

    def execute(self,p,way):
        if p.action!="nudge":
            origin = self.faces[p.index].xy
            before = self.inspections
            super().execute(p,way)
            if p.action=="inspect" and before==self.inspections:
                self.failed.append(origin)
            return
        xy,d = self.paths[p.index]
        self.event("nudge",xy=xy.tolist(),direction=d.tolist(),
                   holder="left" if p.left else "right")
        targets = [(np.r_[q,self.park[6:]] if p.left else np.r_[self.park[:6],q])
                   for q in way]
        start = self.park
        for dst,n in zip([*targets,self.park],(70,40,24,26,38,70),strict=True):
            for q in np.linspace(start,dst,n):
                Controller.move(self,q,1)
            start = dst
        Controller.move(self,self.park,32)
        self.command = self.park.copy()
        self.issued += 300
        self.cleared.append(xy)
        self.previous = [(f,t) for f,t in self.previous if np.linalg.norm(xy-f.xy)>.09]
        self.sightings = []
        self.seen = []
