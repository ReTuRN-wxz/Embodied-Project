# Active arithmetic search | hardware integration notes

Updated 2026-12-15. Simulation is the current deliverable. No end-to-end hardware trial has been run. Keep the hardware changes independent of the held-out simulation. This is a live integration checklist for teammates and coding agents.

## Four-digit handoff

Start with the [digit replay](README.md#four-digit-retrieval) and
[trial protocol](../../worklog/2026-12-15-digits.md). The digital controller
in [digit_policy.py](digit_policy.py) extends the earlier access planner.
It receives one word at a time. Retain the same controller through all three
questions, then clear all state before another pile. Keep the real reverse
mapping and schedule confined to the task setter and evaluator. Read back
the four digits as a string. Repeated digits are legal.

* **Photometry.** Front localization uses fixed color swatches. The new
  correction assumes the median green value of a large, uniform neutral
  background should be 208. This only compensates global exposure changes
  in simulation. Measure the background on the rig and check masks per
  camera under shadows and auto-exposure changes. The wrist images have
  no equivalent table correction. Keep original frames for calibration.
* **Print orientation.** [Oriented](oriented.py) compares print directions
  in the holding hand using two wrist readings. The development variant
  [Registered](registered.py) can combine the front view before grasping
  with the opposite wrist after lifting. The simulator gives opposite
  print-down vectors on the two faces. Photograph the real blocks in a
  fixed jig from both sides and verify this convention on each 6 and 9.
  Check whether the letters remain distinguishable after half a turn.
  Unknown print alignment, slip between readings and camera timing errors
  can all produce confidently wrong digits. Keep unresolved readings
  out of memory. Log the raw pair of images and both measured hand poses.
* **First transfer test.** Replay synchronized front and wrist captures of
  single blocks with different faces up. Separately count missed faces,
  ambiguous readings and wrong accepted pairs. Repeat on a small occluded
  scene before interpreting performance on 26 blocks. The controller
  assumes a calibrated overhead view, known cube size and parallel base
  frames. Hardware inference and command latency are absent from the
  simulated time metric.

### Integration checks for the new search controller

The `flow` variant is a simulation experiment. Reproduce the older
`digits` run before changing the base, scene or exposure models. The
[comparison record](../../worklog/2026-12-15-flow.md) separates development
trials, previously seen scenes and the new test set. Keep the unmodified
controller available as a reference. All joint poses and clearances below
describe the simulated robot only.

| Change | What the simulator assumes | What to verify on recorded rig data |
| --- | --- | --- |
| [Shorter transition](compact.py) | Shoulder pans of ±0.56 rad leave a clear overhead image. A wrist survey leaves the pile unchanged. A sampled tip and wrist check lets some moves start directly from the survey pose. | Compare the free-space masks and face detections at the original and shorter retreat poses. Check the measured approach path, all arm links and camera housings, including tracking error, against the table, pile and other arm. The eleven sampled configurations give no whole-arm collision guarantee. |
| [Second look](recheck.py) | The holding arm keeps the cube still. Two small observer roll changes give independent enough views to confirm a reading. The controller limits extra images to 18 per pile. | Record the two camera timestamps and both measured poses alongside each image. Check for stale frames, motion blur, finger occlusion and slip. Rotating the wrist twice can preserve the same systematic mistake. Measure wrong accepted pairs as well as abstentions, especially for near-symmetric print. |
| [Late recovery](flow.py) | The near strip lies 30 mm above the table and both wrist models project onto that plane. The front and transformed wrist images can be joined. A free route in RGB may allow another grip or a short push. | Check reprojection at the seam using marked locations. Tilted and stacked blocks violate the plane model. Verify unseen obstacles and landing clearance independently. Keep contact recovery disabled on hardware until contact, speed, force, release and stop handling have been validated by the hardware team. |

Suggested integration order

1. Replay synchronized observations with command output disconnected.
   Use `digits` for the original planner and `retry` for the experimental
   face association and retry logic with the original return policy.
   The `compact`, `recheck` and `flow` variants then add transitions,
   in-hand rechecks and late recovery cumulatively. All inherit earlier
   manipulation primitives including pushes. None is a hardware adapter.
2. For each candidate action, record its planned and measured duration,
   maximum joint error, both camera timestamps, holding side, approach,
   observed print and any unexpected contact. Save the original RGB images.
   The `direct` event's `bypassed_ticks` is an interpolation estimate against
   the compact return pose. It is not a measured wall-clock saving.
3. Keep success tied to the exact pair history and answers. Include grasp
   misses, unreadable faces and invalid starts in reporting. Compare the
   whole sequence clock with and without inference, communication and settling.
   The rate limits and fixed holds in simulation do not measure motor torque,
   compliance, latency, driver behavior or real contact conditions.

The two 120-pile simulation comparisons at 36c323a give specific cases
for a transfer test. Extra in-hand reads interpreted the Z reverse as
6 on three of the 15 occasions when they accepted a pair for Z. The
ambiguous letter angle can persist while the observer takes both new
images. Before transferring this decision, record a second view of the
letter itself and require independent evidence for its orientation.
If the print or mounting cannot supply this evidence, leave the digit
unresolved. The separate wrist surveys also misassociated F, Q and O.
Include these plus confusing neighbors in the recorded test set. Preserve
all incorrect distractor reads in the logs even if the requested digits
are correct.

## Handoff for the earlier arithmetic controller

Use [Access](access.py) at 44b8b22 and the [replay command](README.md#start-here-for-the-free-drop-task). Check the [held-out run record](../../worklog/2026-12-15-access.md) before quoting a result. The benchmark uses loose drops and digital output. Access inherits Persistent, Retrieval, Tracked, Selective, Adaptive, Fusion and Active. The extra boundary scan, low sweep, shorter Tempo holds and Parallax votes are separate experiments.

**The simulated gripper force limit is 0.48 N·m.** [SpellConfig](../spell/env.py) overrides the 0.16 N·m default in [LiftConfig](../lift.py). Both arms use the same drive setup. The other five drives per arm have a 10 N·m limit. None of these settings is a measurement on the team robot. The simulated cube is 30 mm wide, density 500 kg/m³ and nominal mass 13.5 g. Its static and dynamic friction parameters are 1.15 and 1.0. Reconcile those assumptions with the team calibration records before treating simulated grasp or release behavior as representative.

For the first integration, keep the planner behind a recorded-observation harness. The essential calls in [session.py](session.py) are construction, setting `digital=True` on the controller and `policy.solve(prompt)`. The controller calls `step(target)` and `cameras(*names)` synchronously. It assumes the former returns 12 measured joints and the latter returns a dictionary of RGB arrays. It calls the event logger for decisions and observations. Do not port the simulator's scoring or audit snapshots. Bind a measured base transform, camera models and calibrated arm kinematics. The current code uses module constants for several of these, including FRONT, BASE_SPACING, PARK, VIEWS and the presentation poses. Replacing the callbacks alone leaves those assumptions in place.

Log each tested condition with a seed or capture ID, joint and camera timestamps, ordered actions, paired observations, grip outcome and failure stage. Review the assigned target, slip, release displacement, disturbance of neighbors and observer clearance separately. The time objective should include actual perception and dispatch time once those measurements exist. The simulation gives a continuous 533.33 s for a three-prompt attempt, which can consume a substantial fraction of a shared test session.

### What changed in the transfer check

The [five-scene sensitivity table](../../worklog/2026-12-15-access.md#transfer-diagnostics) uses the evaluated digital controller. Replaying the first five starts at 0.16 N·m completed 3/5 compared with 1/5 nominal. This is insufficient to recommend a torque value. The entire search path changes after a small contact difference. These runs leave arm-drive torque and velocity calibration open.

Prioritize printed-face capture and exposure control. Multiplying RGB values by 0.85 left only five stored pairs over five sessions compared with 73 at the nominal setting. Raw example lens distortion and a 1.2 px Gaussian blur each yielded 0/5 complete. Exact rectification of the synthetic distortion recovered 2/5. The actual camera needs its own calibration. In the 120-start nominal evaluation the two wrong pairs came from reading Q as O on the wrist. Include that pair, 6 and 9, blank faces and a neighboring same-color cube in the first labeled capture set.

For a small offline comparison run `python -B -m worklog.access_transfer <access-series-directory> <fresh-csv-path>` in the project environment. It reuses frozen nominal scores for seeds 1000–1004. An interrupted run can continue with the same command and CSV. Separate files keep different hardware profiles from mixing. There is no hardware communication in the runner.

**Known failure on the additional words.** In all three episodes reaching
GAME, the wrist saw G but the controller never accepted the reverse 6.
The 25 × 25 template comparison can reject even an ideal 6 because its
distance from a rotated 9 is below the separation threshold. Check whether
the physical markings include an orientation cue and preserve it through
rectification and sampling. Test this independently of the arm before
changing grasp behavior. See the [extra trials](../../worklog/2026-12-15-access.md#exploratory-prompts).

## Task and boundary

A pile contains 26 freely oriented cubes. Each cube has one letter and an opposing symbol. Receive one prompt at a time. Read faces, move cameras or blocks, and reuse earlier observations in the same episode. Return a digital expression and integer. There is no digit placement stage in this version. In simulation the scorer checks all requested correspondences and both strings. No physical answer display, turning pad or special inventory is required on hardware.

- See [measured sensitivity on the prior controller](../../worklog/results/2026-12-15-arithmetic-transfer.csv), [Stack recording replay](../../worklog/stack-calibration/real-data.md) and the [task README](README.md). Recheck the new controller independently. The table of earlier physical HUNT results is a diagnostic of shared assumptions.
- [decision.py](decision.py) only needs estimated faces, evidence, risk and cost. It can run without a simulator scene. Keep hidden keys, actor poses, body contacts, scoring flags and future words outside this interface. Importing simulation helpers in Python does not make their hidden state a permitted observation.
- [session.py](session.py) connects a controller to SAPIEN. For hardware, pass the observed current word, park posture, calibrated kinematics, intrinsics and callbacks into an Active-compatible policy. Set digital mode, call solve(word) and consume expression, answer and memory. Keep the same controller for follow-up words. Reset its entire state on a new pile. Port callbacks to the course runner once its contract is confirmed. No official hardware runner is implemented here.

## Shared work with Lift, Sort and Stack

| Interface | Simulator assumptions | What to verify on the rig |
|---|---|---|
| Joint callback | step(target) returns measured 12-element positions. Commands and feedback in URDF radians, left then right. One tick at 30 Hz, eight physics steps. | Check units, order, signs, neutral positions, limits, state freshness and executed chunk length. Verify timestamps against image capture. The dummy evaluator does not certify the final contract. |
| Camera callback | cameras(*names) returns uint8 RGB 480×640 per requested view. Front pinhole looks down. Wrist images share a pose timestamp with the joint readings. | Estimate intrinsics and distortion for each camera. Rectify all three and update the matching projections. Measure latency, exposure variation and motion blur. |
| Coordinate frames | Right base at origin, x onto table, y toward the left base. The left base is 358 mm away. A top at level n is modelled at 30n mm. | Calibrate both bases, table plane, wrist mounts and camera extrinsics. Measure reprojection residuals at 30, 60 and 90 mm. A table-only homography is insufficient. |
| Motion | Timed waypoints, fixed gripper width thresholds, simulated friction, velocity and torque caps. | Reuse tested reach, grip, slip and release checks. Confirm free staging areas, self-clearance, fixtures and the arm paths for every new wrist survey. The simulated target vectors have not been commissioned on hardware. |
| Cost | Timings in decision.py estimates duration of paired wrist views, single- and two-face inspection and transfer. | Measure wall time from dispatch through settled feedback, including computation, camera waits, failed attempts and recovery. Pass replacement costs in consistent units. Keep comparable failures in the logs. |

## Arithmetic-specific work

1. Collect labelled photos of all real printed faces and blank sides, both in hand and at rest. Validate the orientation and actual inventory with the evaluator. Use the correspondence table for scoring only. Calibrate recognition against new captures from another layout. Report accepted wrong pairings separately from abstentions.
2. Replace reliance on renderer-specific colors and glyphs in explore_vision.py, pile_pick.py and scan.py. The current blank mask allows ±5 RGB values around fixed colors. Reading the templates from the same renderer can overstate accuracy. A wrong association currently persists across words.
3. Validate one grasp and both in-hand views, then a move that uncovers a target. Check the observer's clearance and that the held cube keeps its orientation. The jaw-opening test and colored staging patch are indirect evidence only. A placement on a different cube or a swap between neighbors can go undetected.
4. The planner estimates visibility and grasp clearance from partial detections. Tilted or hidden faces can be missed. The pose match across robot actions uses proximity and yaw. Reacquire after disturbances. Never reuse private simulator actor IDs for tracking.
5. Preserve the same time and inspection budgets across policies. Compare success before interpreting elapsed time. A failed search can stop early. Front-camera calibration, wrist geometry and dual-arm controller changes should each have a small replay test before a full run.

## Free-drop controller changes

The newer digital variants add the following dependencies. Keep the simulator settings in a separate profile from measured hardware values.

* **Partial face fits.** geometry.py uses two RGB palettes under fixed illumination, 30 mm height increments, a pinhole projection and a known font. Replace the palette thresholds, print templates and pixel offsets with calibrated measurements or a detector trained on real photos. Test printed tops, uniform tops and dense groups of similarly colored cubes independently. Check orientation of 6 and 9. Tilts can produce a convincing but fictitious level top.
* **Tracking.** tracks.py and persistent.py use paint chromaticity and a one-to-one spatial match. In a narrow group, similar colors can swap. A partial read may rule out a candidate for one word. A mistaken exclusion can persist. Confirm that an object left the source and appeared at the intended landing site before relying on its identity. Measure release error separately by arm and near the camera boundary. Never use paint to supply a character.
* **Timing.** adaptive.py shortens waypoint holds using nominal joint slew limits. The simulator still clips position commands and limits drive torque. The movement model assumes fixed update rate and settling. Replace holds with measured convergence and timeouts. Recheck payload sag and grip with a moving observer, including long reaches, before trusting the faster schedule. The cost log uses simulated control ticks and omits perception latency.
* **Recovery motion.** Treat the upper nudge in clearing.py and perimeter pull in retrieval.py as simulation experiments. They can hit an unseen object, scatter the pile or make the next observation ambiguous. Keep them disabled for any hardware port until separately validated. A successful digital score imposes no collision, contact force, out-of-view or dropped-block penalty. Log these independently. The evaluator's optional audit data must never flow into the policy.

## Standalone first check

Before actuating either arm, replay labelled real three-camera observations through the proposed reader. Report each pair accepted correctly, each wrong pair and each unresolved target, plus the camera timestamps. The existing Sort recordings have plain colored blocks and cannot establish printed-face accuracy.
