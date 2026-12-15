# Recorded-front Stack evaluation

The nominal camera is the rectified 640×480 pinhole approximation in
`track1/front_profiles.json`. Only the **estimator** receives the two signed
translation errors. Intrinsics, rendered images, physics, reset distribution,
joint limits and scoring stay fixed within a pair. The controller sees RGB
and measured joints. Its auxiliary kinematics scene contains no task objects.

From the repository root on a Linux SAPIEN host with the supplied course
assets and an activated project environment, run the corresponding revision
on a new output path. For the first revision use the commit adding this file.

```bash
bash worklog/stack-rigid/run_pairs.sh first runs/rigid-first
PYTHONPATH=. python worklog/stack-rigid/paired.py first
PYTHONPATH=. python worklog/stack-rigid/check.py
```

The runner processes each group sequentially. The second command can read
the small [paired table](first.csv) without a renderer. When given raw
results, the validator also checks the ordering and equality of initial
poses, model hash, estimator extrinsics, versions, solver options when
present, physics configuration and the reported terminal errors.

Each row has one independently seeded scene. Measurements include failures.
`dx_mm,dy_mm` specify a base-plane shift of the assumed camera origin.
`before` keeps the old free orientation fit and the original single retry
when red cannot be located. `after` uses the wrist translation estimate,
ranks green silhouettes and can rescan for a partial first view while the
simulated arm is still at HOME. Both use the same cross-view correction.
Each run applies only one placement policy per seed. No best-of-N selection.

The real robot has different vision, calibration, joint behavior and
geometry. These paired rates do not measure physical success.
