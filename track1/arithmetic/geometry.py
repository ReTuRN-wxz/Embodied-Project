"""Recover partly covered level faces in the calibrated overhead view."""
from functools import lru_cache

import cv2
import numpy as np

from track1.spell.paint import FACE_GRID
from .bench import FRONT
from .motion import templates
from .session_plan import Top

# Horizontal blank / printed faces under the simulator lighting. No identity
# is attached to a paint. Hardware needs fresh masks and rectified cameras.
SWATCHES = np.array([
    [(161,125,88),(179,28,36),(92,153,53),(187,69,30),
     (186,162,20),(26,124,131),(18,54,106)],
    [(203,158,110),(225,33,44),(113,192,65),(235,85,36),
     (235,205,24),(30,156,165),(20,67,133)],
])


@lru_cache(None)
def bank():
    patterns = templates()
    return list(patterns),np.array(list(patterns.values()),dtype=np.float32)


def decode(patches):
    """Fit white ink independently of cube color with a rotation margin."""
    letters, ref = bank()
    samples = np.asarray(patches,dtype=np.float32).reshape(-1,625)
    samples -= samples.mean(axis=1,keepdims=True)
    samples /= np.maximum(np.linalg.norm(samples,axis=1,keepdims=True),1.e-6)
    errors = 1.-(samples @ ref.T)
    return letters,errors


def outlines(mask, scales):
    # Use the perimeter to propose corner hypotheses, including merged blobs.
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(contour)<480:
            continue
        rect = cv2.minAreaRect(contour)
        if max(rect[1])<30:
            continue
        poly = cv2.approxPolyDP(contour,1.35,True)[:,0].astype(float)+.5
        if len(poly)<3:
            continue
        after = np.roll(poly,-1,axis=0)-poly
        before = np.roll(poly,1,axis=0)-poly
        for pt,a,b in zip(poly,after,before,strict=True):
            la,lb = np.linalg.norm(a),np.linalg.norm(b)
            if min(la,lb)<11 or max(la,lb)<25 or abs(a@b)>.19*la*lb:
                continue
            a = a/la
            b = b/lb
            # The origin of a square is the intersection of two edge offsets.
            vec = (a+np.array([-b[1],b[0]]))
            if np.linalg.norm(vec)<.5:
                continue
            angle = (np.arctan2(*vec[::-1])+np.pi/4)%(np.pi/2)-np.pi/4
            for level,s in enumerate(scales,1):
                if max(la,lb)>s+6:
                    continue
                yield pt+(s-1)*.5*(a+b),angle,level,s
        if max(rect[1])<=62:
            angle = (np.deg2rad(rect[2])+np.pi/4)%(np.pi/2)-np.pi/4
            for level,s in enumerate(scales,1):
                yield np.array(rect[0])+.5,angle,level,s


def fit(mask,scales):
    proposals = list(outlines(mask,scales))
    if not proposals:
        return
    centers,angles,levels,sizes = map(np.array,zip(*proposals))
    # Fit all four edges. A partially occluded square can still have enough
    # exterior color transitions to distinguish the possible support heights.
    c,s = np.cos(angles),np.sin(angles)
    axes = np.stack([np.stack([c,s],1),np.stack([-s,c],1)],1)
    normals = np.concatenate([axes,-axes],axis=1)
    perp = normals[:,:,::-1]*[1,-1]
    along = np.linspace(-.42,.42,17)
    heights = np.arange(-2.,2.5,.5)
    ray = normals[:,:,None,:]*.5 + perp[:,:,None,:]*along[None,None,:,None]
    edge = centers[:,None,None,:]+sizes[:,None,None,None]*ray
    loc = edge[:,:,:,None,:]+normals[:,:,None,None,:]*heights[None,None,:,None]
    u,v = np.floor(loc).astype(int).transpose(4,0,1,2,3)
    h,w = mask.shape
    sample = mask[v.clip(0,h-1),u.clip(0,w-1)]>0
    sample &= (v>=0)&(v<h)&(u>=0)&(u<w)
    near = (sample[:,:,:,2] & ~sample[:,:,:,-3]).mean(axis=2)
    broad = (sample[:,:,:,0] & ~sample[:,:,:,-1]).mean(axis=2)
    quality = (.55*near+.45*broad).mean(axis=1)
    # Prioritize full outlines and suppress multiple proposals for one top.
    used = []
    for i in np.argsort(-quality):
        if quality[i]<.47:
            break
        center = centers[i]
        if any(np.linalg.norm(p-center)<24 for p in used):
            continue
        used.append(center)
        yield center,angles[i],int(levels[i]),float(quality[i])


def recover(rgb,k,*,single_layer=False,keep_ambiguous=False):
    levels = np.arange(1,2 if single_layer else 5)
    scales = (.030 if single_layer else .029)*k[0,0]/(FRONT[2]-.03*levels)
    for printed,colors in enumerate(SWATCHES):
        for color in colors:
            mask = cv2.inRange(rgb,(color-5).astype(np.uint8),(color+5).astype(np.uint8))
            if cv2.countNonZero(mask)<500:
                continue
            for uv,yaw,level,q in fit(mask,scales):
                # The optical u axis is tabletop y. Positive angle in the
                # image therefore corresponds to negative tabletop yaw.
                yaw = -yaw
                scale = k[0,0]/(FRONT[2]-.03*level)
                xy = FRONT[:2]+(uv[::-1]-k[[1,0],2])/scale
                if not printed:
                    yield Top(xy,level,yaw,"?",0,1-q)
                    continue
                angles = yaw + np.arange(4)*np.pi/2
                c,s = np.cos(angles),np.sin(angles)
                axes = np.stack([np.stack([c,-s],1),np.stack([s,c],1)],1)
                grid = uv[::-1][None,:,None]+scale*(axes@FACE_GRID)
                v,u = np.floor(grid).astype(int).transpose(1,0,2)
                if v.min()<0 or u.min()<0 or v.max()>=rgb.shape[0] or u.max()>=rgb.shape[1]:
                    continue
                letters,cost = decode(rgb[v,u].min(axis=2))
                a,b = np.argsort(cost.min(axis=0))[:2]
                spin = int(cost[:,a].argmin())
                if (keep_ambiguous and {letters[a],letters[b]}=={"6","9"}
                        and cost[spin,a]<.18 and cost[:,b].min()<.21):
                    # A hypothesis, never a digit observation on its own.
                    yield Top(xy,level,yaw,"69",spin,float(cost[spin,a]))
                    continue
                if cost[spin,a]<.21 and cost[:,b].min()-cost[spin,a]>.025:
                    yield Top(xy,level,yaw,letters[a],spin,float(cost[spin,a]))


@lru_cache(None)
def rotated_templates():
    names,ref = bank()
    tiles = ref.reshape(-1,25,25)
    return names,np.stack([np.rot90(tiles,i,axes=(1,2)) for i in range(4)]).reshape(-1,625)


def patch_scores(samples, paint):
    """Compare white ink with the projected patch, masking off-color clutter."""
    colors = samples.astype(np.float32)
    ink = np.ptp(colors,axis=2)<28
    match = (colors@paint)>.98*np.linalg.norm(colors,axis=2)
    valid = (match | ink) & (colors.max(axis=2)>0)
    signal = colors.min(axis=2)
    signal -= ((signal*valid).sum(axis=1)/valid.sum(axis=1).clip(1))[:,None]
    signal *= valid
    signal /= np.linalg.norm(signal,axis=1,keepdims=True).clip(1)
    names,ref = rotated_templates()
    costs = 1.-(signal@ref.T).reshape(len(samples),4,len(names)).max(axis=(0,1))
    return costs,(valid&match).mean(),(valid&ink).mean()


def side_observations(face,cameras,front,k,*,incidence=.18):
    """Return side labels and votes for the printed axis of a blank-top cube.

    A fully visible uniform side suggests that both printed faces lie on
    the other axis. This can guide the gripper without inventing a label.
    """
    v,u = np.floor((face.xy-FRONT[:2])*k[0,0]/(FRONT[2]-.03*face.level)+k[[1,0],2]).astype(int)
    top = front[max(0,v-12):v+12,max(0,u-12):u+12]
    if not top.size:
        return [],[]
    paint = np.median(top.reshape(-1,3),axis=0)
    paint /= max(1.,np.linalg.norm(paint))
    center = np.r_[face.xy,.03*face.level-.015]
    down = np.array([0.,0.,-1.])
    offsets = np.array(np.meshgrid([-.0009,0.,.0009],[-.0009,0.,.0009])).reshape(2,-1).T
    marks,votes = [],[]
    for side in range(4):
        a = face.yaw+side*np.pi/2
        normal = np.array([np.cos(a),np.sin(a),0.])
        origin = center+.015*normal
        plane = np.column_stack([down,np.cross(normal,down)])
        for im,projection,eye in cameras:
            if normal@(eye-origin)<incidence*np.linalg.norm(eye-origin):
                continue
            point = projection@np.r_[origin,1.]
            h,w = im.shape[:2]
            if point[2]<.05 or not (0<point[0]/point[2]<w and 0<point[1]/point[2]<h):
                continue

            def sample(grid):
                image = point[None,:,None]+(projection[:,:3]@plane)@grid
                u,v = np.floor(image[:,:2]/image[:,2:]).astype(int).transpose(1,0,2)
                pix = im[v.clip(0,h-1),u.clip(0,w-1)]
                pix[(v<0)|(v>=h)|(u<0)|(u>=w)] = 0
                return pix

            patch = sample(FACE_GRID[None])
            costs,bg,fg = patch_scores(patch,paint)
            if bg>.93 and patch[0].std(axis=0).max()<5:
                votes.append(1-side%2)
                continue
            if bg<.37 or fg<.035:
                continue
            if bg+fg>.93 and fg>.07:
                votes.append(side%2)
            if costs.min()>.56:
                continue
            if costs.min()>.06:
                costs,_,_ = patch_scores(sample(FACE_GRID[None]+offsets[:,:,None]),paint)
            i,j = costs.argsort()[:2]
            if costs[i]<.19 and costs[j]-costs[i]>.035:
                marks.append((side,bank()[0][i],round(float(costs[i]),3)))
    return marks,votes
