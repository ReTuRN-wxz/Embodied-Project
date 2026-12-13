# Stack geometry, December 13

[Interactive results](results.html) · [Dated log](../2026-12-13-stack-geometry.md) · [Real data](real-data.md)

## What runs

CameraStack observes calibrated front and wrist RGB and right-arm joint positions.
World coordinates are in metres, Z points up, joint angles are in radians.
The tabletop fit searches four initial rotations, wraps square symmetry and
estimates a single red heading before pickup. A relaxed initial box fit only
seeds the solver. The descent still checks measured centers before closing.
The URDF tip target is 28 mm above the table, with 0.25 rad wrist reserve
during placement. An empty jaw or missing support signal can abort a placement.
A supported block settles for nine commands before opening, using the median
from the training demonstrations. The policy holds no real-data checkpoint.

Before the final descent, correct a measured horizontal error of (1.5,12] mm.
Subtract the predicted release drift in the local radial/tangential frame.
The radial estimate in mm is 1.094 + 10.351 × (reach in m − 0.23),
clipped to [0,2]. The transverse term is −0.25 mm. The post-release
regrasp threshold stays at 5 mm, with a 1 mm guard band above scoring tolerance.
A marginal miss is preferable to knocking down a stable stack on an uncertain fit.

Optional --cross-view uses two wrist observations above 50 mm with the jaws
open. Both front estimates must agree with the prior within 0.8 mm and the
wrist pair within 0.5 mm. For discrepancy above 1.5 mm, only a projected
shift in (1.5,8] pixels can update the front principal point. Replan once with
open jaws and refresh the original green estimate. Restore the factory
calibration between episodes. This assumes an accurate wrist calibration.
A coherent wrist bias or a moved block can look like a front-camera error.
Leave this off by default pending real paired-camera tests.

## Simulation

Use the [project setup](../../README.md) on a SAPIEN rendering host. Commands
below use a POSIX shell in the repository root. Use fresh output paths.

```sh
export PYTHONPATH=.
d=worklog/stack-calibration
python -m track1.evaluate_stack --front-rgb --seeds 3000 3001 --out runs/stack-smoke
python -m track1.evaluate_stack --front-rgb --cross-view --seeds 7500 --out runs/view-smoke
python "$d/collect.py" standard.json $(seq 3000 3499)
python "$d/collect.py" audit.json $(seq 3000 3099) --trace
python "$d/collect.py" random15.json $(seq 4000 4299) --yaw 15
python "$d/collect.py" weak.json $(seq 6000 6099) --torque .48
python "$d/collect.py" lower.json $(seq 6000 6099) --torque .32
python "$d/collect.py" shifted.json $(seq 7500 7599) --principal-offset 4 0
python "$d/collect.py" corrected.json $(seq 7500 7599) --principal-offset 4 0 --cross-view
python "$d/summary.py" shifted.json corrected.json
```

The standard entry point ends on environment termination. For the reported
metric, collect.py continues the planned retreat through transient success
and measures the final state. To compare with the original, run the same
collector with PYTHONPATH pointing to the 59348f4 checkout and supply --urdf
if needed. Do not use the old policy for the optional cross-view variant.
Keep the simulator's hidden poses and contact fields in scoring and trace
diagnostics only. No regression model receives them.

## Refit and verify

```sh
python "$d/collect.py" train0.json $(seq 1600 1799) --calibrate
python "$d/collect.py" train20.json $(seq 2500 2739) --calibrate --yaw 20
python "$d/fit_release.py" train0.json train20.json
python "$d/fit_release.py" --csv "$d/release.csv"
python "$d/check.py"
python "$d/pose_checks.py"
python "$d/controller_checks.py"
python "$d/report.py"
```

The original fit used scout0.json and scout20.json from the earlier detector
with a 3 mm correction gate. Recollecting with the current detector and gate
is a new experiment. The regression uses only pre-release geometry and
post-release RGB fits with height within 2 mm of 30 mm and tilt below 8°.
Only corrected cases contribute. Historical metrics under runs/geom1213 can
be summarized with python worklog/stack-calibration/export.py runs/geom1213.
Run camera_export.py with the same directory for camera.csv. See export.py for paired filenames. The CSV summaries suffice to rebuild the
page together with frozen.json and camera.csv.

The reported simulations ran with isolated equivalent variants of the code
already on H20. Automatic approval review blocked uploading the local source.
The portable collector, CLI changes and refactored local controller have not
been run together under SAPIEN. Local tests cover synthetic poses, control
guards, calibration reset and real recording replay. Prioritize a full
rendered rerun of this checkout before using the results for submission.

## Superseded experiments

paired.csv documents an earlier 4.2 mm retry trigger on seeds 1500–1529
(26/30 to 27/30). A small-offset retry also dislodged the cube on seed 603.
The adaptive retry profile was dropped. pickup.py and calibrate.py document
early diagnostic comparisons. Do not pool those runs with frozen.csv.
