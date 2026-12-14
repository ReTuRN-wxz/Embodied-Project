"""Offline test using the V2 file adapter, synthetic feedback and recorded RGB."""
import os
import csv
import json
import logging
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

import av
import numpy as np
from track1 import stack_record as rec
from track1.stack_inspection import inspect_stack
import stack_lab

# Reuse the camera fixture and the V2 adapter checks, including inactive capture.
from check import adapter, reset, obs, start, scene, args, root

folder = Path(mkdtemp(dir=root/"runs", prefix="lab-test-"))
stack_lab.LAB = folder
print("Offline diagnostic output", folder)
logger = logging.getLogger("robot_console.run")
logger.setLevel(logging.INFO)


def event(name, **extra):
    logger.info(json.dumps(dict(event="operation_"+name, time=time.time(), task="stack", **extra)))


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def attach(video):
    handler = rec.Recorder(folder, video)
    logger.addHandler(handler)
    rec.ACTIVE = handler
    return handler


def detach(handler):
    rec.ACTIVE = None
    logger.removeHandler(handler)
    handler.drain()
    assert not any(ep.error for ep in handler.episodes)


handler = attach(True)
event("started", operation="check")
event("finished")
assert not handler.episodes
event("started", operation="run")
p = reset()
assert inspect_stack(p.controller,None,[None]*3,[None]*3,np.full((3,6),31.))["reason"] == "release unconfirmed"
image = scene(p.controller,[.20,-.04],[.24,.05])
q = start.copy()
streams = [av.open(str(args.data/f"videos/observation.images.{v}/chunk-000/file-000.mp4")) for v in rec.VIEWS]
sources = [s.decode(video=0) for s in streams]
# Real RGB between planner checkpoints, synthetic geometries at checkpoints.
support = None
paced = bool(os.getenv("STACK_TEST_PACED"))
for step in range(410):
    tic = time.perf_counter()
    inputs = obs(q, image)
    if 1 <= step <= 30:
        inputs["images"] = {k:next(source).to_ndarray(format="rgb24") for k,source in zip(rec.VIEWS,sources)}
        if not paced:
            time.sleep(1/30)
    q = adapter.get_action(inputs).copy()
    if p.phase in ("close","lift","carry","align_above","seat","settle"):
        q[5] = p.controller.profile["width"]
    if p.phase == "seat":
        if support is None:
            support = q[:5].copy()
        q[:5] = support
    if p.finished:
        break
    if paced:
        time.sleep(max(0, 1/30-(time.perf_counter()-tic)))
for s in streams:
    s.close()
assert p.finished and p.phase == "retreat"
event("finished")
detach(handler)
ep = handler.episodes[0]
path = ep.path
if paced:
    assert ep.dropped == 0, ep.dropped
assert len(read_csv(path/"states.csv")) == len(read_csv(path/"actions.csv")) == step+1
rows = read_csv(path/"perception.csv")
assert len(rows) == step+1 == ep.frames+ep.dropped
for view in rec.VIEWS:
    with av.open(str(path/(view+".mp4"))) as source:
        pts = [round(f.time*1000) for f in source.decode(video=0)]
        assert len(pts) >= 20 and pts == [int(r["video_ms"]) for r in rows if r["video_ms"]]
print("Saved frames, skipped under stress, state rows",ep.frames,ep.dropped,len(rows))
assert json.loads((path/"result.json").read_text())["result"] == "unreviewed"
stack_lab.label(path.name,"pass","offline")
assert read_csv(folder/"summary.csv")[0]["result"] == "pass"
handler = attach(False)
for end in ("stopped","error","interrupted"):
    event("started",operation="run")
    reset()
    adapter.get_action(obs(start, image))
    if end != "interrupted":
        event(end)
detach(handler)
for ep in handler.episodes:
    assert not list(ep.path.glob("*.mp4"))
    assert (ep.path/"result.json").exists()
assert len(read_csv(folder/"summary.csv")) == 4
print("Passed check exclusion, synced MP4, marking, metrics-only, Stop, error and shutdown")
stack_lab.verify()
