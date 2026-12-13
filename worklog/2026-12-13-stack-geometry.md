# 2026-12-13 · Camera Stack geometry

[Interactive report](stack-calibration/results.html) · [Setup and commands](stack-calibration/README.md) · [Real recording protocol](stack-calibration/real-data.md)

## Scope and provenance

Base 59348f4 plus the Stack changes in this entry. H20 used its own existing
source tree with isolated experiment variants under
/data/wuxuzheng/projects/stack-repro/geom1213. The starting front_policy.py
matched the base. Automatic approval review rejected uploading the local
project source. The simulation numbers describe those H20 implementations.
The local version passes yaw explicitly, restores temporary calibration on
generator exit and separates instrumentation from control. This checkout
still needs an end-to-end Linux SAPIEN run. No physical robot was operated.

The host used Python 3.13, SAPIEN 3.0.3, Gymnasium 1.2.3, NumPy 2.5.5,
SciPy 1.17.0. The command pattern from the experiment directory was

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=frozen /data/wuxuzheng/envs/stack-repro/bin/python -P evaluate.py heldnew.json $(seq 3000 3499) > heldnew.log
```

The evaluator matched local runs/stack-reseat/evaluate.py. Use -P to prevent
the adjacent track1 directory shadowing the variant. Raw result mirrors are
in ignored runs/geom1213. The portable collector is in stack-calibration.
The controller consumes RGB, camera calibration, measured joints and known
cube size. The simulator evaluates final released contact, stationary for
15 steps, XY ≤4 mm, height error ≤2 mm, tilt ≤8°, linear speed ≤0.015 m/s
and angular speed ≤0.20 rad/s, 700-step cap. No scoring thresholds changed.

## Iterations

1. An early 4.2 mm retry trigger improved one case in 30 but caused a slip on
   another start. Retain the original 5 mm guard. Diagnose the initial grasp.
2. Analyze 24,883 real frames. 79 training episodes supplied paired labels
   and the median nine-tick settling interval. The 19 complete replay
   recordings had detectable phases, with joint measurements contributing
   to both predictions and labels. Runs real1213 and real1213-v3 were
   identical under recursive file comparison. Native-unit residuals in
   streaming replay fell from 2.006 to 1.113 before pickup and 0.728 to
   0.601 before placement against zero-motion prediction. Offline only.
3. Development seeds 1600–1799, cumulative variants. Baseline 157/200,
   dwell 164, 24 mm target plus dwell 187, revised wrist reserve and
   initialization 196, 28 mm target 200. The 28 mm value is the tip frame
   Z, not the cube center. Assess tilt and aperture change separately.
4. Estimate tabletop yaw under occlusion. Use development traces scout0
   (1600–1799) and scout20 (2500–2739, both cubes independently rotated
   within ±20°). Fit on 380 visually accepted measurements. Freeze the
   pose, placement and release parameters before the paired comparisons.
5. Test for calibration sensitivity separately on 7000–7059. A front-only
   four-pixel horizontal shift stopped pickup on every start. Two consistent
   wrist estimates and a replan restored 60/60. Freeze the optional update
   and test on 7500–7599, with/without the same injected shifts. See
   [camera.csv](stack-calibration/camera.csv). With correct calibration
   the two result files matched exactly. Wrist miscalibration remains untested.

## Frozen comparisons

| Conditions | Seeds | Original | Updated |
|---|---|---:|---:|
| Standard 0.64 N·m | 3000–3499 | 392/500 | 490/500 |
| Independent ±15° | 4000–4299 | 52/300 | 295/300 |
| 0.48 N·m | 6000–6099 | 78/100 | 100/100 |
| 0.32 N·m | 6000–6099 | 79/100 | 99/100 |

[Per seed](stack-calibration/frozen.csv) · [Summaries](stack-calibration/frozen.json) · [Lift audit](stack-calibration/grip.csv)

Standard starts gained 101 and lost 3. Median XY error fell from 2.54 to
0.81 mm. The 10 misses ended after retreat, at 4.01–6.06 mm. Nine had
uncertain visual verdicts and one was flagged but did not execute regrasp.
In a trace rerun of 3000–3099, lift-end tilt medians fell from 22.44° to
0.77° among cases reaching lift. Rotation seed 4092 scored success but
stopped during lift_clear, giving 294/300 if completed retreat is required.
Seed 4105 stopped before closing. The other four rotation failures missed
the center. No training or threshold changes followed these comparisons.

The longest updated sequence in the four groups was 429 commands, 14.3 s
at 30 Hz excluding inference and I/O. With the optional camera correction
and vertical shift, one retry reached 671 steps (22.4 s). Course staff described a planned
roughly 45 s console limit. The actual runner limit is unverified. No change
to the robot console or simulator horizon. Next verify the exact checkout,
camera calibration, units, timing and observed jaw behavior on the test setup.
