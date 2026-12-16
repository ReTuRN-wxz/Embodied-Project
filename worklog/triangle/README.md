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

## Single-arm push follow-up · 2026-12-16

Base e3552fd plus this change. Same scoring, geometry, software and 30
fixed-heading layouts as the direct-release pilot. Only the transfer and
finish differ. The front RGB fit still determines the pickups. The push
uses predefined waypoints without seam feedback. Simulator poses and
contact histories are scored after execution. No hardware commands.

Both arms release low (30 mm URDF frame height), with a nominal 29 mm gap.
Left parks. Right closes above the table, turning the pinch axis to +X.
It descends behind the green apex and sweeps the fixed finger side along
+Y in 28 increments, then backs away before lifting. Reference height
12 mm is a model coordinate, not physical clearance. Red is free to move.
The low 5 mm development variant hit the table and was discarded.

[Paired results](push.csv) on seeds 100–129. 23/30 vs 11/30. Fifteen gains,
three regressions. Six failures above 3 mm gap, one above 4 mm longitudinal
offset. Median gap 29.145 mm before the push and 1.46 mm after withdrawal.
No detected right arm/table contact during the push or inter-arm collision
in these 30 runs. Development seeds 0–4 were separate. The initial orientation
and friction are fixed. Do not infer real robot clearance or success.

Use the setup above, then run from the repo root.

```sh
PYTHONPATH=. python worklog/triangle/run.py push30 26 28 28 30 100 --push
PYTHONPATH=. python worklog/triangle/score.py push30
```

Local runs/push/p1*.jsonl used identical targets batched over SSH.
The local runner sends the sweep one waypoint at a time. The seed 0
recording adds an observer camera for video only. Local full.mp4 and
slow.mp4 under runs/push show a 28.8 mm gap closing to 0.31 mm.
Next test visual remeasurement after withdrawal before a second push.

## Translation bias and visual nudges · 2026-12-16

[Paired simulation results](bias.csv). Each front frame has the same ±1 px
translation per axis per trial. The two release targets independently receive
uniform ±4 mm Y offsets. The controller estimates translation from the dark
table T in this 640×480 fixture. No true poses or injected errors are used
to decide whether to nudge. This does not calibrate camera rotation or depth.

After withdrawal, check blank pixels between colors on 18 central rows.
Reject weak or inconsistent views. If the seam is 1–10 px, approach in
2 mm steps, then 1 mm steps, extending the previous endpoint by 1 mm.
Withdraw and repeat only if the gap shrank by at least 0.25 px and is still
visible. Two extra strokes cost 244 ticks, total 1229 at 30 Hz (~41 s).
A third would exceed 45 s. Reject right-arm table contact during pushing.
A discarded fast reapproach scraped the table. Final stepped corrections
had no such contact. Occlusion can hide a gap when both pieces rotate.

| Seeds | Raw fixed | Registered fixed | Up to one | Up to two |
|---|---:|---:|---:|---:|
| 200–223 development | 8/24 | 18/24 | 19/24 | 19/24 |
| 300–323 additional | untested | 19/24 | 19/24 | 20/24 |

These are exploratory trials. Both batches informed the approach revision.
Identical action sequences share one rollout. Reran changed branches,
including all 10 nudge cases. The exploratory cap was three but none
requested a third. Seed 300 ended at 10.10, 6.05 and 2.65 mm across the
three registered variants. Only one case used two corrections.
Do not interpret these rates as hardware performance.

Run from the repo root, varying --corrections=0/1/2 and omitting
--register for raw fixed. Use unique result names.

```sh
PYTHONPATH=. python worklog/triangle/run.py aligned2 26 28 28 24 300 --push --bias --register --corrections=2
PYTHONPATH=. python worklog/triangle/score.py aligned2
```

## Close placement before side pushing · 2026-12-16

On development seeds 200–207, reducing nominal separation to 11 mm
with the original release displaced the red prism by 31.8 mm in seed 200.
A narrower green release and withdrawal (0.20 and 0.24 jaw commands)
with 15 mm nominal separation passed 8/8. Red is 1 mm above the common
Y reference and green 14 mm below it. The closed right hand starts at
Y=117 mm and sweeps to 162 mm. The feedback rules are unchanged.

[Paired results](close.csv) on fresh seeds 400–423 with identical initial
placements, image translations and release offsets. Original passed 19/24,
close passed 24/24. Mean absolute endpoint gaps at tick 695 were 29.49
and 15.49 mm, falling to 2.26 and 1.21 mm at the end. Neither sweep
logged table contact. These are combined changes, tested with fixed
starting orientations and simulated friction only. Video seed 203 is a
development example, excluded from the comparison. Runs used the batched
physics worker. To repeat with the single-host runner use

```sh
PYTHONPATH=. python worklog/triangle/run.py original24 26 28 28 24 400 --push --bias --register --corrections=2
PYTHONPATH=. python worklog/triangle/run.py close24 26 28 14 24 400 --push --bias --register --corrections=2 --close-place
PYTHONPATH=. python worklog/triangle/score.py original24 close24
```

## Table friction sensitivity · 2026-12-16

[Results](friction.csv) for close placement on seeds 400–411 with bias,
registration and two allowed corrections. The default table material
(new) reported 0.30 static and dynamic friction. Replacing the table
collision shape material after scene construction with PhysxMaterial(mu,
mu, 0) reproduced the default at 0.30 (mid, same seeds, not extra trials).
At 0.15 (half) and 0.05 (ice), 10/12 passed in each case vs 12/12.
The block material stayed at 1.15/1.0. These are material parameters,
not measured pair friction. The separate both stress test also changed
the prism material to 0.05/0.05, affecting finger contacts (11/12).

Red motion is net XY displacement of its long-edge midpoint from tick 695
to finish. In half 410 red was already misplaced before pushing. In half
411 red moved 14.83 mm. In ice 407 and 409 the seam closed but tangential
offset exceeded 4 mm. The current score does not bound global drift.

## Optional left brace · 2026-12-16

[Results](brace.csv) paired with [single-arm sweeps](friction.csv) on
400–411. These are exploratory, with 407–409 also used to tune the motion.
The initial simultaneous approach caused wrist/gripper collisions. The
retained variant stages the right hand first, then closes the left hand
with its pinch axis along +Y. The left tip stops at Y=218 mm while the
right continues to 158 mm. Both back off in 1 mm increments before
checking the seam. The left hand stays nearby during optional nudges.

| Table material | Single | Braced | Mean red motion single / braced (mm) |
|---|---:|---:|---:|
| mid 0.30 | 12/12 | 5/12 | 5.32 / 4.58 |
| half 0.15 | 10/12 | 11/12 | 8.60 / 3.92 |
| ice 0.05 | 10/12 | 11/12 | 8.61 / 3.70 |

No inter-arm or sweep table contact in these 36 final simulations.
Left contact with red in 35. Half 410 missed red during placement.
All seven mid failures exceeded 3 mm seam gap. Keep bracing optional.
The endpoint, timing and release changed together. Hardware untested.
Batched worker generated results. Single-host equivalent below, changing
the output name and table coefficient per run.

```sh
PYTHONPATH=. python worklog/triangle/run.py braceIce 26 28 14 12 400 --push --close-place --brace --table-mu=0.05 --register --bias --corrections=2
PYTHONPATH=. python worklog/triangle/score.py braceIce
```

## Recorded camera profiles and normalized console · 2026-12-16

Reused the two [Sort camera fits](../2026-12-15-front-real.md). On the 100
released initial RGB frames, identify selected sort 49 times and sort_late
51 times. All passed rectification and stripe alignment. This includes fit
frames and contains no triangle trials. Projection of the join at
(202,179,30) mm is near (313,196) or (329,192) px. In both views red is
on the right. Align translation using projected table bands and measure
the central seam relative to that projection. Wrist images are unused.

[Paired simulation](views.csv) on eight fresh starts 500–507 repeated
under two rectified views and three table materials. Image bias ±1 px
per axis, release offsets up to 4 mm, fixed opposing orientation. With
recorded views, the left stop moved 218 to 224 mm and the right 158 to
162 mm after pilot trials on 400–403. Other runs keep the old endpoints.
Sort passed 8/8 at each friction. Late Sort passed 6/8 at each friction.
There were 39 left brace contacts, zero logged arm collisions or sweep
scrapes. Three misses exceeded tangential tolerance, two exceeded gap
tolerance and one exceeded angle tolerance. These trials used the batched
physics worker with direct simulator targets. The shared generator was
also replayed for both videos (503, 0.30). No live robot was connected.

From the repo root with SAPIEN, course assets and the corrected model:

```sh
export PYTHONPATH=.
for view in sort sort_late; do
  for mu in 0.30 0.15 0.05; do
    id="test_${view}_${mu}"
    python worklog/triangle/run.py "$id" 26 28 14 8 500 --push --close-place --brace --bias --register --corrections=2 --view="$view" --table-mu="$mu"
    python worklog/triangle/score.py "$id"
  done
  python worklog/triangle/run.py "capture$view" 26 28 14 1 503 --push --close-place --brace --bias --register --corrections=2 --view="$view" --table-mu=0.30 video
done
PYTHONPATH=".:${CONSOLE}/scripts" python worklog/triangle/check_v2.py
```

The separate triangle_v2_policy.py adapter accepts normalized dual-arm
states with console scales, raw front RGB and the prompt
"join the triangles along their longest edges". Only for a designated
Bonus run through the Sort slot, TRIANGLE_SORT_TRANSPORT=1 allows the
Sort prompt. Keep it unset for required tasks. TRIANGLE_CALIBRATION points
to a rig JSON with reset_deg_pct (2 × 6, five angles in degrees and jaw
percentage) and jaw_pct (2 × 6, measured jaw percentages corresponding to
simulation openings 0, .20, .24, .28, .45 and 1). Left row first. The
assumed base spacing is 358 mm. Fixture values in check_v2.py are
synthetic and unsuitable for hardware. Both approximate inverse-warp
replays finished in 1068 ticks with ideal joint tracking. They do not
test real grip, latency, jaw feedback, arbitrary rotations or slippage.
The policy uses encoder state for initialization and bounds checks, then
timed targets and RGB checks. Small corrections can consume most of 45 s.

## Robustness check · 2026-12-16

[All runs](robustness.csv). Cross each of eight starts with two camera
profiles and three table materials, as above. These are repeated measures,
not 48 independent layouts. Keep the original 3 mm gap / 4 mm offset /
5 degree angle and 30-frame stability checks. Only recorded brace runs
and the triangle V2 adapter use the new correction.

| Seeds | Run | Change from dcb83b6 | Pass |
|---|---|---|---|
| 500–507 | test | original | 42/48 |
| 500–507 | yaw | rotate green carry axis by −4 degrees | 30/48 |
| 500–507 | less | stop sweep at 160 mm | 43/48 |
| 500–507 | cent | refine bounds using silhouette centroid | 44/48 |
| 500–507 | combo | centroid plus short sweep | 43/48 |
| 500–507 | trim | centroid plus green release X=201 mm | 47/48 |
| 600–607 | base | original | 43/48 |
| 600–607 | fresh | same as trim | 48/48 |

Use the preceding commands with start 500 or 600. The two original
runs correspond to dcb83b6. The second set of starts had baseline results
available before the candidate was finalized. No test pose is used at
runtime. The centroid update uses the projected convex hull of the six
vertices and ignores shifts of 1.5 mm or larger. The 1 mm release adjustment
compensates observed positive X slide. Keep the previous first push distance.
On the first batch sort dropped 24 to 23 and sort_late rose 18 to 24.
Seed 502 on ice in sort missed by 0.71 mm tangentially. On the second
batch sort rose 21 to 24 and sort_late rose 22 to 24. Of 96 updated runs,
69 recorded red contact by the left brace, none logged a sweep scrape or
arm collision. The others can succeed without pressing against the stop.

Offline normalized adapter check also repeats both inverse-warp replays
with ±3 pixel diagonal translations. All six completed with bounded commands.
It uses ideal tracking and fixed image snapshots, not physical outcomes.
The original camera assumptions, friction range and fixed opposing initial
orientation still apply. Real jaws are uncalibrated for these prisms.
