"""Project independent synthetic tabletop cubes at varied headings, then recover pose."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

with patch.dict(sys.modules, {"track1.lift": SimpleNamespace(CUBE_HALF=.015)}):
    from track1.stack_inspection import fit_observed_cube
    from track1.front_cube import FrontCubeLocator

intrinsics = np.array([[570.,0,320],[0,570.,240],[0,0,1]])
extrinsics = np.array([[1.,0,0,-.22],[0,-1.,0,0],[0,0,-1.,.46]])
locator = FrontCubeLocator(intrinsics, extrinsics)
policy = SimpleNamespace(locator=locator)
rows, cols = np.mgrid[0:480,0:640]
for angle in [-30, -10, -5, 0, 5, 10, 30]:
    for xy in [np.array([.18,-.04]), np.array([.25,.05])]:
        corners = Rotation.from_euler("z", angle, degrees=True).apply(locator.corners)
        xyz = corners + [*xy, 0]
        uv = (xyz @ extrinsics[:,:3].T + extrinsics[:,3]) @ intrinsics.T
        edges = ConvexHull(uv[:,:2] / uv[:,2:]).equations
        mask = np.ones((480,640), bool)
        for a,b,c in edges:
            mask &= (cols+.5)*a+(rows+.5)*b+c <= 0
        image = np.zeros((480,640,3),np.uint8)
        image[mask,0] = 220
        fit = fit_observed_cube(policy, [(image, intrinsics, extrinsics)], "red", xy + .002, tabletop=True)
        assert fit is not None and abs(np.rad2deg(fit[2])-angle)<2, (angle, fit)
        refined = locator.tabletop_red_center(image, intrinsics, extrinsics, xy+.002, fit[2])
        assert refined is not None and np.linalg.norm(refined-xy)<.001, (angle, refined)
assert locator.locate(np.zeros_like(image), max_residual_px=5) is None
print("Passed 14 pose fits and missing-color rejection")
