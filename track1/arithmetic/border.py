"""Inspect the near camera boundary with both wrists at a known height."""
import cv2
import numpy as np

from .access import Access
from .bench import FRONT
from .decision import Option
from .explore_vision import projectors
from .geometry import recover

# Aim at the shared near edge. Keep both wrists above the drop layers.
NEAR = np.array([1.1777,-1.2897,.4864,1.658,1.7456,0.,
                 -1.1801,-1.2896,.4863,1.658,1.4941,0.])
PAD = 140


def strip(cameras,k):
    """Inverse-warp the plane z=30 mm to an extension of the front camera.

    Return an RGB strip with 140 new rows plus a 70 pixel overlap. Regions
    outside both wrist frustums have no data. The plane model is for single
    blocks at the edge, never for estimating the height of a tower.
    """
    height = PAD+70
    v,u = np.indices((height,640))
    xy = (np.array([v-PAD,u]).reshape(2,-1)-k[[1,0],2:3])*(FRONT[2]-.03)/k[0,0]
    world = np.vstack([FRONT[:2,None]+xy,np.full(xy.shape[1],.03),np.ones(xy.shape[1])])
    tile = np.zeros((height,640,3),np.uint8)
    best = np.full((height,640),-np.inf)
    for image,proj,eye in cameras:
        pu,pv,depth = (proj@world).reshape(3,height,640)
        a,b = (pu/depth-.5).astype('f'),(pv/depth-.5).astype('f')
        border = np.minimum.reduce([a,b,639-a,479-b])
        keep = (depth>0)&(border>4)&(border>best)
        sample = cv2.remap(image,a,b,cv2.INTER_NEAREST)
        tile[keep] = sample[keep]
        best[keep] = border[keep]
    return tile


class Border(Access):
    """Survey the overhead blind strip only after the initial low-risk picks."""
    edge_after = 12
    edge_visits = 2
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.raw_k = self.k
        self.tile = None
        self.visits = 0
        self.last_border = -100

    def observe(self):
        self.k = self.raw_k
        super().observe()

    def detect(self):
        super().detect()
        if self.tile is None:
            return
        self.k = self.raw_k.copy()
        self.k[1,2] += PAD
        self.rgb = np.concatenate([self.tile[:PAD],self.rgb])
        for face in recover(self.tile,self.k,single_layer=True):
            if (face.level==1 and .023<face.xy[0]<.110 and .045<face.xy[1]<.313
                    and all(np.linalg.norm(face.xy-g.xy)>.020 for g in self.faces)):
                self.faces.append(face)

    def front_after_release(self):
        front = super().front_after_release()
        return front if self.tile is None else np.concatenate([self.tile[:PAD],front])

    def look(self,index):
        if index!=len(self.views):
            return super().look(index)
        self.event("scan",retry=True,vantage=index)
        self.travel(self.park,NEAR,75,20)
        images = self.cameras("left_wrist","right_wrist")
        self.tile = strip(projectors(images,self.joints,self.arm),self.raw_k)
        self.travel(NEAR,self.park,75,20)
        self.refresh()
        self.visits += 1
        self.total_views += 1
        self.last_border = self.survey_at = self.tries
        self.event("survey",vantage=index,left=[],right=[],pairs=[],memory=self.memory.copy(),
                   edge_faces=sum(int(f.xy[0]<.11) for f in self.faces))

    def plan_action(self,missing,views_left):
        self.allow_border = views_left
        return super().plan_action(missing,views_left)

    def rank(self,options):
        ordered = super().rank(options)
        if (self.allow_border and self.visits<self.edge_visits and self.tile is None
                and self.tries>=self.edge_after and self.tries-self.last_border>=5):
            ordered.append(Option("view",len(self.views),.31,0.,self.timings.view))
        return sorted(ordered,key=lambda p:-p.score)

    def execute(self,p,way):
        xy = self.paths[p.index][0] if p.action=="nudge" else self.faces[p.index].xy
        changed = (xy[0]<.17 or (self.stage is not None and self.stage[0][0]<.15))
        super().execute(p,way)
        if changed:
            self.tile = None
