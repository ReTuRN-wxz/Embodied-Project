"""Evaluate front localisation and side reading without a policy feedback path."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from track1.spell.paint import BACK
from .active import Active, VIEWS
from .explore_vision import blanks, projectors, side_marks
from .geometry import recover, side_observations
from .session_env import Session
from .session_plan import localize


def capture(env, seed, root):
    scene = env.start(seed,"loose")
    if not scene["settled"] or scene["fallen"]:
        print("Unstable start",seed)
        return
    agent = Active(env.controller(),env.cameras["front"].get_intrinsic_matrix(),env.home_action,
                   lambda target:env.step(target)[0]["state"]["arm"],env.render_cameras,
                   lambda *args,**kw:None,"active")
    folder = root/str(seed)
    folder.mkdir()
    Image.fromarray(env.render()).save(folder/"front.png")
    keys = sorted(env.blocks)

    def poses():
        return np.array([env.blocks[k][0].pose.to_transformation_matrix() for k in keys])

    initial = poses()
    qs,names = [],[]
    for i,pose in enumerate(VIEWS):
        agent.travel(agent.park,pose,75,20)
        for name,rgb in env.render_cameras("left_wrist","right_wrist").items():
            names.append(f"{i}{name}.png")
            Image.fromarray(rgb).save(folder/names[-1])
        qs.append(agent.joints)
        agent.travel(pose,agent.park,75,20)
    # Only the offline scoring code reads these poses and identity labels.
    np.savez(folder/"labels.npz",keys=keys,poses=initial,end=poses(),q=qs,k=agent.k,names=names)


def score(folder,arm):
    def image(path):
        with Image.open(path) as im:
            return np.array(im)
    front = image(folder/"front.png")
    cameras = []
    with np.load(folder/"labels.npz") as labels:
        k = labels["k"]
        for i,q in enumerate(labels["q"]):
            views = {name:image(folder/f"{i}{name}.png") for name in ("left_wrist","right_wrist")}
            cameras.extend(projectors(views,q,arm))
        poses = labels["poses"]
        keys = labels["keys"]
        moved = np.linalg.norm(labels["end"][:,:3,3]-poses[:,:3,3],axis=1)
    out = Counter(cubes=len(keys),moved_over_5mm=int((moved>.005).sum()))
    for m in poses:
        out["level" if max(abs(m[2,:3]))>.99 else "tilted"] += 1
        out["blank"] += int(abs(m[2,2])<=.99 and max(abs(m[2,:3]))>.99)
    methods = {"original":list(localize(front,k).values())+list(blanks(front,k)),
               "partial":list(recover(front,k))}
    for name,faces in methods.items():
        classified = set()
        for f in faces:
            pos = np.r_[f.xy,.03*f.level-.015]
            d = np.linalg.norm(poses[:,:3,3]-pos,axis=1)
            j = d.argmin()
            if d[j]>.005 or j in classified:
                out[name+"_unmatched"] += 1
                continue
            classified.add(j)
            key,m = keys[j],poses[j]
            if max(abs(m[2,:3]))<=.99:
                continue
            out[name+"_level"] += 1
            if abs(m[2,2])>.99:
                out[name+"_top_ok"] += int(f.glyph==(key if m[2,2]>0 else BACK[key]))
                continue
            out[name+"_blank"] += 1
            if f.glyph!="?":
                continue
            angle = np.arctan2(m[1,2],m[0,2])
            side = round((angle-f.yaw)/(np.pi/2))%4
            correct = {side:key,(side+2)%4:BACK[key]}
            evidence = (list(side_marks(f,cameras)) if name=="original"
                        else side_observations(f,cameras,front,k)[0])
            marks = {i for i,ch,_ in evidence if correct.get(i)==ch}
            out[name+"_two"] += int(len(marks)==2)
            out[name+"_any"] += bool(marks)
            out[name+"_wrong"] += any(correct.get(i)!=ch for i,ch,_ in evidence)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--collect",action="store_true")
    parser.add_argument("--seeds",nargs="+",type=int,
                        default=[*range(300,305),*range(400,405),*range(510,520),*range(600,620)])
    args = parser.parse_args()
    if args.collect:
        args.directory.mkdir(parents=True)
        for seed in args.seeds:
            env = Session(["HUNT"],digital=True)
            try:
                capture(env,seed,args.directory)
            finally:
                env.close()
    env = Session(["HUNT"],digital=True)
    try:
        arm = env.controller()
    finally:
        env.close()
    counts = sum((score(args.directory/str(s),arm) for s in args.seeds),Counter())
    print(dict(sorted(counts.items())))


if __name__=="__main__":
    main()
