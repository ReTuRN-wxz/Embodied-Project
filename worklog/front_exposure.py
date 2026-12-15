"""Measure front-view localization before and after table-based exposure correction."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from track1.arithmetic.geometry import recover
from track1.arithmetic.session_plan import localize
from track1.spell.paint import BACK
from .arithmetic_transfer import normalize_table


def score(rgb,k,poses,keys):
    faces = list(recover(rgb,k))
    for face in localize(rgb,k).values():
        if all(np.linalg.norm(face.xy-g.xy)>.018 for g in faces):
            faces.append(face)
    hits,printed = set(),set()
    for face in faces:
        point = np.r_[face.xy,.03*face.level-.015]
        distance = np.linalg.norm(poses[:,:3,3]-point,axis=1)
        j = distance.argmin()
        if distance[j]>=.005 or max(abs(poses[j,2,:3]))<=.99:
            continue
        hits.add(j)
        sign = poses[j,2,2]
        if abs(sign)>.99 and face.glyph==(keys[j] if sign>0 else BACK[keys[j]]):
            printed.add(j)
    return Counter(localized=len(hits),printed=len(printed),proposals=len(faces))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("observations",type=Path)
    args = parser.parse_args()
    totals = {}
    files = sorted(args.observations.glob("*/front.png"))
    if not files:
        parser.error("Provide captures from track1.arithmetic.diagnose --collect")
    for path in files:
        rgb = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        with np.load(path.with_name("labels.npz")) as z:
            k,poses,keys = z["k"],z["poses"],z["keys"]
        for scale in (.70,.85,1.,1.12):
            raw = cv2.convertScaleAbs(rgb,alpha=scale)
            for name,image in (("raw",raw),("normalized",normalize_table(raw))):
                totals.setdefault((scale,name),Counter()).update(score(image,k,poses,keys))
    print(len(files),"captures")
    for condition,counts in totals.items():
        print(*condition,dict(counts))


if __name__=="__main__":
    main()
