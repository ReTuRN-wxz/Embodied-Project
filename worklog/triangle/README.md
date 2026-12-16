# Small triangular prisms · 2026-12-16

Physics feasibility pilot on c4e7c65. Two equal triangular prisms with 41 mm
long edge, 20 mm triangle altitude and 30 mm extrusion, approximating
the small block in Figure 3. A pair and exact dimensions remain unconfirmed.
The joined outline is approximately square. Simulated density 500 kg/m³,
friction 1.15/1.0, jaw torque 0.16 Nm. No glue or object pose overrides after reset.

Front RGB projected-bounds fit assumes a known opposing orientation. Random
long-edge midpoints in metres, right base frame, x in [0.19,0.23] and y at
0.179 ± uniform(0.09,0.135). Sequential vertical grasp across apex and long
edge, 26 mm tip offset, height 28 mm. The second gripper releases from
a 60 mm tip height to avoid the first prism. This involves a free drop and
is unsuitable for hardware as tested. No wrist correction or seam feedback.

[Held-out trials](../triangle-small.csv) on seeds 100–129 passed 11/30.
All 30 recorded both jaw grasps above 25 mm. Require parked arms,
no inter-arm contact, both upright within 8 degrees, settled on the table,
and the final 30 frames within 3 mm mean absolute endpoint gap,
4 mm tangential offset and 5 degrees of opposite-edge alignment.
Reject projected penetration beyond 0.5 mm. For tipped pieces the projected
edge measurements are diagnostic only. Of 19 failures, 16 had a green edge
midpoint height near 14.32 mm, consistent with tipping onto a sloping face.
Development seeds 0–7 tested clearance, offset and release height.
Success and failure clips replay seeds 0 and 1, excluded from held-out counts.

Local RGB planner on macOS in embodied-geometry, H20 Linux SAPIEN 3.0.3
worker with corrected SO-101 URDF and the same harness style as the
[three-cube pilot](../2026-12-16-symmetry-physics.md). Local raw files in
runs/tri-demo/test{100,110,120}.jsonl and triangle-{success,failure}.mp4.
For single-host reproduction use a SAPIEN machine with the course model.
The scripts below switch the worker transport to a local subprocess.
Arguments are run name, tip offset mm, height mm, second target offset mm,
count and starting seed. Append video for JPEG frames. Use new run names.

```sh
export PYTHONPATH=.
python worklog/triangle/run.py small 26 28 0 30 100
python worklog/triangle/score.py small
python worklog/triangle/run.py demo 26 28 0 1 0 video
```

Next test a supported release away from the seam and a short table-level push.
