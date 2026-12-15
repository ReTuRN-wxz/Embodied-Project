"""One-factor sensitivity checks for HUNT. Run from the repository root with -m."""
import argparse
from collections import deque
import json

import cv2
import numpy as np
import sapien

from track1.arithmetic.session import run
from track1.arithmetic.digit_policy import normalize_table
from track1.arithmetic.session_env import Session, JAWS
from track1.spell.paint import BACK

# Example coefficients in track1_reference_scripts/scripts/distort.py.
DIST = np.array([-.735413911, .949258417, .000189059234, -.00200351391, -.864150312])
CASES = ("nominal", "grip16", "grip32", "shift", "lens", "rectified", "blur",
         "dark", "latency", "friction", "joint", "dark_corrected")


class Stress(Session):
    def __init__(self, case, *, words=("HUNT",), digital=False):
        self.case = case
        self.running = False
        super().__init__(words, digital=digital)
        self.commands = deque([self.home_action.copy() for _ in range(2)])

    def start(self, seed, layout):
        scene = super().start(seed, layout)
        # All perturbations start AFTER the same nominal pile has settled.
        if self.case in ("grip16", "grip32"):
            for joint in self.joints[5::6]:
                joint.set_drive_properties(stiffness=2, damping=.12,
                                           force_limit=.16 if self.case == "grip16" else .32)
        if self.case == "friction":
            material = sapien.physx.PhysxMaterial(.55, .45, 0.)
            jaws = [link for arm in self.robots.values() for link in arm.links
                    if link.entity.name in JAWS]
            assert len(jaws) == 4
            for body in jaws + [b for _, b in self.blocks.values()]:
                for shape in body.collision_shapes:
                    shape.physical_material = material
        if self.case in ("lens", "rectified"):
            self.k = self.cameras["front"].get_intrinsic_matrix().astype(float)
            uv = np.indices((480, 640))[::-1].transpose(1, 2, 0).astype(np.float32)
            self.mapping = cv2.undistortPoints(uv.reshape(-1, 1, 2), self.k, DIST,
                                                P=self.k).reshape(480, 640, 2)
        self.running = True
        return scene

    def step(self, action):
        if self.running and self.case == "latency":
            self.commands.append(action.copy())
            action = self.commands.popleft()
        if self.running and self.case == "joint":
            action = action.copy()
            action[[0, 6]] += np.deg2rad(1.)
        return super().step(action)

    def render(self):
        # Record the unchanged scene for the reset digest, before sensor effects.
        return super().render_cameras("front")["front"]

    def render_cameras(self, *views):
        images = super().render_cameras(*views)
        if not self.running:
            return images
        if self.case == "blur":
            return {v: cv2.GaussianBlur(a, (0, 0), 1.2) for v, a in images.items()}
        if self.case in ("dark","dark_corrected"):
            dim = {v: cv2.convertScaleAbs(a, alpha=.85) for v, a in images.items()}
            if self.case=="dark_corrected" and "front" in dim:
                dim["front"] = normalize_table(dim["front"])
            return dim
        if "front" in images:
            a = images["front"]
            if self.case == "shift":
                # A 4 px horizontal registration error, like the Stack stress test.
                images["front"] = cv2.copyMakeBorder(a[:, 4:], 0, 0, 0, 4, cv2.BORDER_REPLICATE)
            if self.case in ("lens", "rectified"):
                raw = cv2.remap(a, self.mapping, None, cv2.INTER_LINEAR)
                images["front"] = (cv2.undistort(raw, self.k, DIST) if self.case == "rectified"
                                   else raw)
        return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[300, 301, 302])
    parser.add_argument("--layout", choices=["edge", "loose"], default="edge")
    parser.add_argument("--probes", type=int, default=2)
    args = parser.parse_args()
    for case in args.cases:
        for seed in args.seeds:
            env = Stress(case)
            try:
                method = "planned" if args.layout == "edge" else "explore"
                r = run(env, seed, args.layout, method, probes=args.probes)
                memory = r["questions"][0]["memory"] if r["questions"] else {}
                print(json.dumps(dict(case=case, layout=args.layout, seed=seed,
                      digest=r["initial_sha256"], solved=r["success"], status=r["status"],
                      found="".join(k for k in "HUNT" if memory.get(k) == BACK[k]),
                      wrong=[k for k in memory if memory[k] != BACK[k]],
                      inspections=r["inspections"], seconds=round(r["elapsed_sim_s"], 2))),
                      flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    main()
