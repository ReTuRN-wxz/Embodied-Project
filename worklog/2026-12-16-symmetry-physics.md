# Three-cube nominal physics · 2026-12-16

Base c4e7c65, unmodified SymmetryPolicy. [Trial rows](symmetry-nominal.csv).
60/60 across ten shared layouts and six commands. Simulation only.
No hardware, V2 normalization, timing model or domain randomization.
The red placement error reached 9.82 mm against a 12 mm limit.
The midpoint error ranged from 1.02 to 5.85 mm (limit 8 mm).
Median commanded trajectory duration 20.50 s at 30 Hz, excluding compute
and network time. Distinct seeds 0–9, zero initial yaw.

Used a split harness because SAPIEN was unavailable on the local Mac.
Local embodied-geometry ran the RGB and joint policy and scoring.
The existing H20 SAPIEN Sort scene with corrected SO-101 URDF used a
third dynamic cube, nominal wrist and front views, 0.16 Nm jaws and
sequential target updates. The worker logged contacts per physics substep
and returned the state trace for scoring after each attempt. Require both
designated grasps above 25 mm centre height, no arm collision or yellow
touch or displacement beyond 5 mm, parked arms, settled cubes and the
task's geometry tolerances for 30 consecutive control steps. A pilot
and two recorded repeats are excluded. One launcher failed before
starting any trial and the complete green-forward 80 batch was restarted.

Local artifacts under runs/sym-demo include run.py, physics.py, six
JSONL logs, symmetry-horizontal.mp4 and symmetry-diagonal.mp4.
Use the [native evaluator](../track1/symmetry/README.md) on a SAPIEN
host with the same seeds for a separate reproduction. Its monolithic
entry point was not used in this run.
