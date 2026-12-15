"""Compare overhead and oblique wrist RGB readings before touching the pile."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from track1.spell.paint import BACK, FACE_GRID
from .bench import BASE_SPACING, Bench
from .motion import BoardReader
from .pile import drop

LOOK = np.array([.6651, -1.6111, .7744, 1.658, -1.8399, 0.,
                 -.667, -1.6107, .7742, 1.658, -1.2073, 0.])
VIEWS = ("front", "left_wrist", "right_wrist")


def reads(rgb):
    """Find quadrilateral boundaries and rectify the ink in four orientations."""
    contours = []
    for threshold in (18, 45, 85):
        edges = cv2.Canny(rgb, threshold, 2*threshold)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours.extend(cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0])
    # Order in (u,v) to agree with the template's (row,column) convention.
    square = np.float32([[-1,-1], [1,-1], [1,1], [-1,1]])*.015
    hits = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 620 or area > 18000:
            continue
        corners = cv2.approxPolyDP(contour, .035*cv2.arcLength(contour, True), True)
        if len(corners) != 4 or not cv2.isContourConvex(corners):
            continue
        quad = corners[:, 0].astype(np.float32)
        if cv2.contourArea(quad, oriented=True) < 0:
            quad = quad[::-1].copy()
        transform = cv2.getPerspectiveTransform(square, quad)
        costs = {}
        for turn in range(4):
            grid = np.linalg.matrix_power(np.array([[0,-1],[1,0]]),turn) @ FACE_GRID[::-1]
            for scale in (1., 1.07):
                uv = cv2.perspectiveTransform((scale*grid.T)[None], transform)[0]
                u, v = np.rint(uv.T).astype(int)
                for ch, cost in BoardReader.read_print(rgb, u, v).items():
                    costs[ch] = min(costs.get(ch, 1.), cost)
        a, b = sorted(costs, key=costs.get)[:2]
        if costs[a] < .24 and costs[b] - costs[a] > .035:
            uv = transform[:2, 2]
            hits.append((costs[a], a, uv, quad))
    accepted = []
    for hit in sorted(hits, key=lambda h: h[0]):
        if all(np.linalg.norm(hit[2]-other[2]) > 12 for other in accepted):
            accepted.append(hit)
    return accepted


def score(env, view, image, detections, media):
    # Only scoring projects the true painted face centres and queries poses.
    camera = env.cameras[view]
    projection = camera.get_intrinsic_matrix() @ camera.get_extrinsic_matrix()
    centers = []
    for k, (actor, _) in env.blocks.items():
        pose = actor.pose.to_transformation_matrix()
        for sign, ch in ((1, k), (-1, BACK[k])):
            world = pose @ [0, 0, .015*sign, 1]
            u, v, z = projection @ world
            if z <= 0 or (camera.get_global_pose().p - world[:3]) @ pose[:3, 2]*sign <= 0:
                continue
            centers.append((np.array([u, v])/z, k, ch))
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    records = []
    for cost, ch, uv, quad in detections:
        matches = [(np.linalg.norm(pt-uv), k, c) for pt, k, c in centers]
        dist, key, truth = min(matches, default=(np.inf, None, None))
        ok = bool(dist <= 6 and ch == truth)
        records.append(dict(uv=uv.tolist(), glyph=ch, cost=cost, correct=ok,
                            block=key if dist <= 6 else None))
        points = [tuple(p) for p in quad.tolist()]
        draw.line(points + [points[0]], fill="cyan" if ok else "red", width=2)
        label = {"×": "*", "÷": "/"}.get(ch, ch)
        draw.text(min(points, key=lambda p:p[1]), label, font=ImageFont.load_default(size=16),
                  fill="white", stroke_width=2, stroke_fill="black")
    if media:
        picture.save(media/f"{view}.png")
    return records


def match_faces(left, right, images, arm, joints):
    """Pair opposite faces by their 3-D geometry, without a key or object IDs."""
    half = .0145
    square = np.float64([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]]) * half

    def estimate(detections, view, q, base_y):
        # Each quadrilateral is a known-size face. Translate from its centre
        # to the cube centre along the inward normal.
        tip = arm._tip_transform(q).astype(float)
        tip[1, 3] += base_y
        camera = arm.wrist_from_tip @ np.linalg.inv(tip)
        for i, (_, glyph, uv, quad) in enumerate(detections):
            ok, rot, trans = cv2.solvePnP(square, quad.astype(float), arm.wrist_intrinsics,
                                          None, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            inward = cv2.Rodrigues(rot)[0][:, 2]
            if inward @ trans.ravel() < 0:
                inward = -inward
            center = camera[:, :3].T @ (trans.ravel() + .015*inward - camera[:, 3])
            # Compare paint across views to reject differently coloured neighbours.
            samples = (.80*quad + .20*uv).astype(int)
            paint = np.median(images[view][samples[:,1], samples[:,0]], axis=0)
            yield i, glyph, center, camera[:, :3].T @ inward, paint/max(np.linalg.norm(paint), 1.)

    a = list(estimate(left, "left_wrist", joints[:5], BASE_SPACING))
    b = list(estimate(right, "right_wrist", joints[6:11], 0.))
    matches = []
    for i, x, p, n, color in a:
        for j, y, q, m, other in b:
            if x.isalpha() == y.isalpha():
                continue
            distance = np.linalg.norm(p-q)
            if distance < .020 and n@m < -.90 and np.linalg.norm(color-other) < .16:
                matches.append((i, j, float(distance)))
    # Abstain on ambiguous associations.
    return [(i,j,d) for i,j,d in matches
            if sum(u == i or v == j for u,v,_ in matches) == 1]


def trial(env, arm, seed, media):
    scene = drop(env, seed)
    contact = False
    for _ in range(90):
        obs, *_ = env.step(LOOK)
        for pair in env._active_contacts():
            if (any(k.startswith(("left_", "right_")) for k in pair)
                    and any(k.startswith("tile_") for k in pair)):
                contact = True
    if media:
        media.mkdir()
        Image.fromarray(env.overview()).save(media/"overview.png")
    images = env.render_cameras(*VIEWS)
    detections = {v: reads(im) for v, im in images.items()}
    matches = match_faces(detections["left_wrist"], detections["right_wrist"],
                          images, arm, obs["state"]["arm"])
    rows = {v: score(env, v, im, detections[v], media) for v, im in images.items()}
    pairs = []
    for i, j, distance in matches:
        a, b = rows["left_wrist"][i], rows["right_wrist"][j]
        pairs.append(dict(left=a["glyph"], right=b["glyph"], distance_m=distance,
                          correct=a["correct"] and b["correct"] and a["block"] == b["block"]))
    found = {v: {r["block"] for r in rows[v] if r["correct"]} for v in VIEWS}
    union = set.union(*found.values())
    extras = union - found["front"]
    tilted = {k for k, (a, _) in env.blocks.items()
              if max(abs(a.pose.to_transformation_matrix()[2, :3])) < np.cos(np.deg2rad(8))}
    sideways = {k for k, (a, _) in env.blocks.items()
                if abs(a.pose.to_transformation_matrix()[2, 2]) < np.sin(np.deg2rad(8))} - tilted
    return dict(seed=seed, settled=scene["settled"], contact=contact,
                overhead=len(found["front"]), combined=len(union),
                extra_sides=len(extras & sideways), extra_tilt=len(extras & tilted),
                sides=len(sideways), tilted=len(tilted), detections=rows, pairs=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = p.parse_args()
    args.out.mkdir(parents=True)
    env = Bench()
    try:
        arm = env.controller()
        rows = []
        for seed in args.seeds:
            row = trial(env, arm, seed, args.out/str(seed))
            rows.append(row)
            print(ascii({k:v for k,v in row.items() if k != "detections"}), flush=True)
        hits = [h for r in rows for view in r["detections"].values() for h in view]
        pairs = [pair for r in rows for pair in r["pairs"]]
        summary = {k:sum(r[k] for r in rows) for k in ("overhead", "combined", "extra_sides",
                   "extra_tilt", "sides", "tilted", "contact", "settled")}
        summary.update(reads=len(hits), correct_reads=sum(h["correct"] for h in hits),
                       matches=len(pairs), correct_matches=sum(pair["correct"] for pair in pairs))
        print(summary)
        report = dict(sapien=version("sapien"), opencv=cv2.__version__, summary=summary, trials=rows)
        (args.out/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    main()
