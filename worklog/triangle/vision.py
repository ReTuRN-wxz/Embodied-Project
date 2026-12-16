"""Dual-arm recording geometry. Inputs to the locator are rectified RGB."""
import numpy as np
from track1.real_front import identify, profile
from track1.stack_v2 import Rectifier
from track1.front_cube import FrontCubeLocator
from worklog.triangle.feedback import seam_pixels


class TriangleView:
    @classmethod
    def raw(cls, rgb):
        return cls(identify(rgb, 'sort'))

    def __init__(self, name):
        if name not in ('sort', 'sort_late'):
            raise ValueError('Need a dual-arm recording profile')
        self.name = name
        cfg = profile(name)
        self.k = np.asarray(cfg['rectified_K'])
        self.ex = np.asarray(cfg['front_from_base'])
        self.rectify = Rectifier(np.asarray(cfg['front_K']), cfg['front_dist'], self.k)
        self.center = self.project([[.202, .179, .030]])[0]

    def project(self, xyz):
        return FrontCubeLocator._project(np.asarray(xyz), self.k, self.ex)

    def align(self, rgb):
        # Locate tape centers, rejecting occluded scans. Fit translation only.
        dark = rgb.mean(axis=2) < 100
        delta = []
        for dimension, lines in enumerate(((.092, .266), (.141, .323))):
            errors = []
            for line in lines:
                pts = ([[x, line, .0002] for x in np.linspace(.17, .29, 30)]
                       if dimension == 0 else
                       [[line, y, .0002] for y in np.linspace(.11, .25, 30)])
                for uv in self.project(pts):
                    u, v = np.floor(uv).astype(int)
                    row = dark[v] if dimension == 0 else dark[:, u]
                    edges = np.flatnonzero(np.diff(np.r_[False, row, False].astype(int)))
                    for a, b in edges.reshape(-1, 2):
                        err = (a+b)/2 - uv[dimension]
                        if 10 <= b-a <= 24 and abs(err) < 6:
                            errors.append(err)
            if len(errors) < 12:
                raise ValueError('Table stripes obscured')
            delta.append(int(np.rint(np.median(errors))))
        return np.roll(rgb, (-delta[1], -delta[0]), axis=(0, 1))

    def seam(self, rgb):
        u, v = np.rint(self.center).astype(int)
        # In recorded views +Y points right. Put red on the left for the gap test.
        crop = rgb[v-9:v+9, u-45:u+45]
        return seam_pixels(crop[:, ::-1] if self.ex[0, 1] > 0 else crop, cropped=True)


def refine_center(locator, rgb, color, xy):
    """Refine a bounds fit using the centroid of the projected triangular prism."""
    from scipy.ndimage import binary_fill_holes
    from scipy.spatial import ConvexHull

    pixels = locator._colored_pixels(rgb, color)
    if pixels is None:
        return xy
    mask = np.zeros(rgb.shape[:2], bool)
    mask[pixels[:, 1].astype(int), pixels[:, 0].astype(int)] = True
    center = np.array(np.nonzero(binary_fill_holes(mask))).mean(axis=1)[::-1] + .5

    def centroid(point):
        uv = locator._project(locator.corners + [*point, 0], locator.intrinsics,
                              locator.world_to_camera)
        v = uv[ConvexHull(uv).vertices]
        w = np.roll(v, -1, axis=0)
        area = v[:, 0]*w[:, 1] - v[:, 1]*w[:, 0]
        return ((v+w)*area[:, None]).sum(axis=0)/(3*area.sum())

    proj = centroid(xy)
    jac = np.column_stack([(centroid(xy+h)-proj)/.0001 for h in np.eye(2)*.0001])
    delta = np.linalg.solve(jac, center-proj)
    # Ignore corrections inconsistent with the original fit (e.g. occlusion).
    return xy + delta if np.linalg.norm(delta) < .0015 else xy
