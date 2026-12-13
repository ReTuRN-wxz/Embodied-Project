# Real Stack calibration and observation replay, 2026-12-13

The locally released course archive has SHA-256
`a5fdbe5774d60cdd3e1e1791410e44f163126ab122407b45e706768b72ad71b8`.
See [the course audit](../2026-11-25-midterm.md#course-demonstrations).
The source was read in place. No course images, raw trajectories, or checkpoints
are included in Git. The course bundle and robot calibrations remain local.

## Reproduction

From the repository root, with Python 3.11, NumPy 2.4.6, SciPy 1.17.1,
PyArrow 26.0.1 and PyAV 18.1.0 in the embodied-geometry environment:

```sh
mamba run -n embodied-geometry sh worklog/stack-calibration/real_pipeline.sh \
    /path/to/eai/stack runs/stack-demo-replay
```

This command requires an unused output directory. The two complete analysis
runs on this machine used runs/real1213 and runs/real1213-check. A different
PyAV decoder or floating-point library can produce small differences.

## Labels and model inputs

* 100 episodes / 24,883 frames. Episode ID modulo five equal to four is the
  20-episode replay partition. No episode contributes frames to both sides.
  This partition was examined during development, so the replay metrics are
  diagnostic, and the independent simulator comparison is reported separately.
* Each frame has action and state in the order pan, lift, elbow, flex, roll,
  gripper. Keep the native values. No conversion to simulator radians is
  implied. The observation and recorded action at the same row are paired
  to identify sustained jaw resistance. The action is not supplied to the
  predictor. A label identifies a phase in the recording, not verified force.
* Recording 19 remains near constant opening. Recording 91 shows closure
  without a detected reopening. Both remain in the manifest and are excluded
  from paired event labels. Thus 79 training and 19 replay episodes have both
  events. Each trajectory is limited to one sustained interval. Re-grasps
  and incomplete recordings are not reliable training examples.
* AV1 RGB streams use 640 by 480 at 30 Hz. Metadata offsets align each
  episode to its shard. Sample every third frame, beginning at local frame
  zero. Use the largest connected colored component at spatial stride 3.
  Each NPY row contains episode, local frame, then area, center u/v, span u/v
  for red and again for green. Absent colors have zero area and center -1,-1.
  No camera calibration is inferred from the simulator.
* The wrist detector learns from frames at least six ticks inside the held
  interval versus frames more than twelve ticks outside. On replay, 450
  positive frames and 964 negative frames gave TP 450, FP 20, TN 944, FN 0.
  Neighboring frames are correlated. The joint-assisted observer votes over
  three images and checks the training IQR of the measured opening, extended
  by twice the IQR at each end. This uses an input related to the label.
  It cannot independently establish pickup success. No genuine slip benchmark
  or hardware deployment has been performed.
* The initial front estimate uses the first four sampled masks for each color.
  A quadratic image-plane fit estimates the first four joint readings at grip
  or release. A square's centroid does not constrain wrist roll. Keep these
  values as diagnostic references only. They are insufficient for open-loop
  placement and camera-specific.
* Wrist correction labels are the median of the last three measured poses
  through the event minus the current first five joint readings. Only frames
  3–24 ticks before each event train the regressor. Fit robust regressions
  with current color appearance and seven past/current state samples. Choose
  inputs per joint via four episode folds within training. No future image,
  state, or event timestamp enters inference. The streaming replay uses the
  detected stage. In evaluation, a missing or mismatched estimate counts as
  predicting zero remaining motion. The window used for scoring still comes
  from retrospective event labels.

## What transferred

Median stationary interval before opening was nine ticks in the training
recordings. This is measured from the last time any of the first five joints
was more than one native unit away from its value at opening. At 30 Hz the
controller waits those 0.30 s after its existing support test. The raw real
opening interval, RGB appearance models and native joint changes are specific
to the recorded robot. They run in the read-only observer, not the simulator's
action path. The geometry policy uses its own calibrated RGB and joint state.

For offline integration, initialize `StackObserver(output_directory)` from
`track1.stack_replay`. Call `reset()` for each trajectory and `update(q, rgb)`
at 30 Hz with wrist RGB every third tick and None otherwise. A missing stage
or residual means the observer abstained. Do not treat a residual as an
actuator command. The evaluation console, calibration and time limit must
be checked on the actual test setup.

## Streaming results

[Per-recording summary](replay.json) contains no images or joint trajectories.
The pick and seat triples give the zero-motion error, predicted error and
estimate coverage. Errors average the absolute residual over five joints,
then over scored frames and finally over the 19 complete replay recordings.
They are in native joint units, with no mapping to end-effector millimetres.

| Stage | Zero motion | Replay | Coverage | Recordings improved |
|---|---:|---:|---:|---:|
| Before pickup | 2.006 | 1.113 | 98.7% | 19/19 |
| Before opening | 0.728 | 0.601 | 96.6% | 13/19 |

The six non-improving placement recordings include episode 64, where
prediction raised the mean error by 0.286 native units. The first positive
held estimate arrived 2–5 ticks after the closure label. These measurements
do not establish independent detection of drops. The real residual predictor
stays outside the action path.
