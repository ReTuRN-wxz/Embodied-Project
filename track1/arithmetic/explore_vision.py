"""RGB estimates of unprinted top faces and their exposed side marks."""
import cv2
import numpy as np
from scipy import ndimage

from track1.spell.paint import FACE_GRID
from .bench import BASE_SPACING, FRONT
from .motion import BoardReader
from .scan import reads
from .session_plan import Top


def blanks(rgb, k):
    # Flat sides have the same hue but 80% of the printed-face albedo.
    # Check the whole palette, without assigning letters from paint.
    for color in [(161,125,88), (180,26,36), (92,153,53), (187,69,30),
                  (186,162,20), (26,124,131), (18,54,106)]:
        low = np.maximum(0, np.array(color)-5).astype(np.uint8)
        high = (np.array(color)+5).astype(np.uint8)
        mask = cv2.inRange(rgb, low, high)
        components, _ = ndimage.label(mask)
        for label, box in enumerate(ndimage.find_objects(components), 1):
            v, u = np.where(components[box] == label)
            if len(u) < 1200:
                continue
            pixels = np.array([v+box[0].start+.5-k[1,2], u+box[1].start+.5-k[0,2]])
            yaw = BoardReader._heading(pixels)
            c, s = np.cos(yaw), np.sin(yaw)
            axes = np.array([[c,-s], [s,c]])
            local = axes.T @ pixels
            lo,hi = np.quantile(local,[.03,.97],axis=1)
            w = (hi-lo)/.94
            if np.ptp(w) > 5 or len(u) < .83*np.prod(w):
                continue
            side_lengths = .029*k[0,0]/(FRONT[2]-.03*np.arange(1,5))
            level = int(np.abs(side_lengths-w.mean()).argmin())+1
            if abs(w.mean()-side_lengths[level-1]) > 3:
                continue
            center = axes @ (hi+lo)/2
            pos = FRONT[:2] + center*(FRONT[2]-.03*level)/k[0,0]
            yield Top(pos, level, yaw, "?", 0, float(1-len(u)/np.prod(w)))


def projectors(images, joints, arm):
    for i, view in enumerate(("left_wrist", "right_wrist")):
        tip = arm._tip_transform(joints[i*6:i*6+5]).astype(float)
        tip[1,3] += 0. if i else BASE_SPACING
        extrinsic = arm.wrist_from_tip @ np.linalg.inv(tip)
        eye = -extrinsic[:,:3].T @ extrinsic[:,3]
        yield images[view], arm.wrist_intrinsics @ extrinsic, eye


def locations(hits, projection, k):
    """Coarse wrist sightings for prioritization only, never commanded grasps."""
    square = np.float64([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*.0145
    extrinsic = np.linalg.solve(k,projection)
    for cost,glyph,_,quad in hits:
        if not glyph.isalpha() or cost > .19:
            continue
        ok,r,t = cv2.solvePnP(square,quad.astype(float),k,None,flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        inward = cv2.Rodrigues(r)[0][:,2]
        if inward @ t.ravel() < 0:
            inward = -inward
        center = extrinsic[:,:3].T @ (t.ravel()+.015*inward-extrinsic[:,3])
        if .0 < center[2] < .14:
            yield glyph,center[:2]


def classify(patch):
    # Square image ordered as row, column. Resolve arbitrary quarter turns.
    costs = {}
    for turns in range(4):
        tile = np.rot90(patch, turns)
        v,u = np.indices(tile.shape[:2])
        for glyph, cost in BoardReader.read_print(tile,u.ravel(),v.ravel()).items():
            costs[glyph] = min(cost, costs.get(glyph, 1.))
    a,b = sorted(costs,key=costs.get)[:2]
    return a, costs[a], costs[b]-costs[a]


def side_marks(face, cameras):
    center = np.r_[face.xy, .03*face.level-.015]
    for i in range(4):
        angle = face.yaw + i*np.pi/2
        normal = np.array([np.cos(angle), np.sin(angle), 0.])
        origin = center + .015*normal
        down = np.array([0., 0., -1.])
        grid = origin[:,None] + np.column_stack((down,np.cross(normal,down))) @ FACE_GRID
        for image, projection, eye in cameras:
            delta = eye-origin
            if normal @ delta < .32*np.linalg.norm(delta):
                continue
            uvz = projection @ np.vstack([grid, np.ones(grid.shape[1])])
            u,v = np.floor(uvz[:2]/uvz[2]).astype(int)
            if uvz[2].min() <= 0 or min(u)<0 or min(v)<0 or max(u)>=640 or max(v)>=480:
                continue
            patch = image[v,u].reshape(25,25,3)
            if np.std(patch.min(axis=2)) < 16:
                continue
            ch, cost, margin = classify(patch)
            if cost < .28 and margin > .025:
                yield i, ch, round(float(cost),3)


def held_patches(image):
    """Yield centered silhouette patches with the original pixel coordinates."""
    mask = (np.ptp(image, axis=2)>24).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,np.ones((6,6),np.uint8))
    contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.pointPolygonTest(contour, (320.,240.), False)<0:
            continue
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) < 85 or max(rect[1]) > 139:
            continue
        quad = cv2.boxPoints(rect)
        square = np.float32([[-1,-1],[1,-1],[1,1],[-1,1]])*.0146
        transform = cv2.getPerspectiveTransform(square,quad)
        uv = cv2.perspectiveTransform(FACE_GRID[::-1].T[None],transform)[0]
        u,v = np.rint(uv.T).astype(int)
        patch = image[v,u].reshape(25,25,3)
        yield patch,uv.reshape(25,25,2)


def held_side(image):
    # The camera looks almost squarely at the side between the jaws.
    silhouette = None
    for patch,_ in held_patches(image):
        ch, cost, gap = classify(patch)
        if cost < .20 and gap > .022:
            silhouette = ch
    # A tilted grasp may show two surfaces. Rectify the printed quadrilateral
    # instead of treating the silhouette of both surfaces as a single square.
    candidates = [ch for cost,ch,uv,quad in reads(image)
                  if cost < .17 and np.linalg.norm(uv-[320.,240.]) < 56
                  and cv2.contourArea(quad) > 5500]
    if not candidates:
        return silhouette
    if len(candidates) != 1 or silhouette not in (None,candidates[0]):
        return None
    return candidates[0]


def paint_vector(patch):
    """Lighting-normalized paint estimate, excluding white ink and gray fingers."""
    pixels = patch[np.ptp(patch,axis=2)>45]
    if len(pixels) < 80:
        return None
    rgb = np.median(pixels,axis=0)
    return rgb / np.linalg.norm(rgb)


def same_paint(front, k, face, wrist):
    """Reject a top/bottom association if the gripper picked up a neighbour."""
    v,u = np.rint((face.xy-FRONT[:2])*k[0,0]/(FRONT[2]-.03*face.level)+k[[1,0],2]).astype(int)
    before = paint_vector(front[v-15:v+16,u-15:u+16])
    after = paint_vector(wrist[206:274,286:354])
    return before is not None and after is not None and np.linalg.norm(before-after) < .17
