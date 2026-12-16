# SO-101 block search

## Four-digit retrieval

[Task definition, demo walkthrough and results](../../worklog/2026-12-15-digits.md)

The [follow-up evaluation](../../worklog/2026-12-15-flow.md) tests shorter
transitions, repeated wrist readings during one grasp and recovery from a
blocked search. For a new run, use `--method flow` in the session command
below and change the output directory. The short video exporter supports
the original `digits` recording and the `flow` replay below.
Check `python -m track1.arithmetic.check_flow`
and the [hardware limitations](SIM2REAL.md) before adapting the new policy.

For the new recovery demo with SAID, GOAT and VIEW, run from the project root.

```powershell
$py = ".venv/Scripts/python.exe"
& $py -B -m track1.arithmetic.session --method flow --layout loose --seeds 3286 --schedule worklog/2026-12-15-unseen-seeds.csv --probes 40 --audit --render --out runs/arithmetic/replay-flow
& $py -B -m track1.arithmetic.short_demo runs/arithmetic/replay-flow
```

The current task is to answer three consecutive four-letter words on a
single free drop of all 26 blocks. Each reply is the four reverse digits
in word order. The robot learns pairs during the episode and can reuse a
pair for repeated letters. It does not get the reverse mapping, the list
of evaluation words or future prompts. Read the
[trial definition and commands](../../worklog/2026-12-15-digits.md) and
[hardware handoff](SIM2REAL.md).

After the [project setup](../../README.md#setup), run from the project root
with the local course bundle and PyAV. Use a fresh output directory.

```powershell
$py = ".venv/Scripts/python.exe"
& $py -B -m track1.arithmetic.check_digits
& $py -B -m track1.arithmetic.session --method digits --layout loose --seeds 2024 --schedule worklog/2026-12-15-digit-seeds.csv --probes 40 --audit --render --out runs/arithmetic/replay-digits
& $py -B -m track1.arithmetic.short_demo runs/arithmetic/replay-digits
```

The 30-second meeting cut is `runs/arithmetic/replay-digits/SO-101-four-digits-30s.mp4`.
The 72-second replay is `runs/arithmetic/replay-digits/replay/sequence.mp4`. This selected
success uses STOP, FOOT and SOAP. O fills two positions in FOOT from a
single remembered pair. To choose your own words, replace `--schedule`
and its path with `--words HIDE TIDE SITE`. Use words supported by the
[digit schedule](digit_schedule.py). The separate `registered` method
adds a cross-camera orientation check and is experimental.

The following sections describe the earlier arithmetic task.

## Start here for the free-drop task

[Results and demo](../../worklog/2026-12-15-access.md) ·
[Run record](../../worklog/2026-12-15-access.md) ·
[Hardware handoff](SIM2REAL.md)

Run from the repository root after the [project setup](../../README.md#setup).
Use the supplied course bundle and PyAV for recording. Give every run a fresh
directory. The example replays one selected success from the 120-pile evaluation.

```powershell
$python = ".venv/Scripts/python.exe"
& $python -B -m track1.arithmetic.session --method access --layout loose --output digital --probes 40 --seeds 1020 --render --audit --out runs/arithmetic/replay-access
& $python -B -m track1.arithmetic.review runs/arithmetic/replay-access
```

Play `replay/sequence.mp4` under the output directory. In this example the
I block covers T. After a failed approach and a second grasp of H, the robot
finishes HUNT in 171 simulated seconds including the drop. It then needs
one new pair for each remaining question. The final clock reads 193.87 s.
The [evaluation commands](../../worklog/2026-12-15-access.md) reproduce
the whole comparison including failures.

The controller takes the current word, calibrated RGB and measured joints.
Given a new pile, clear the whole controller state. Keep it between prompts
on the same pile. With `--method access` the policy plans over wrist surveys,
in-hand inspections, moving blockers and limited clearing motions. It can
also choose to move a neighbor of an unread block if the jaws have no
clear approach. Up to 40 manipulations per prompt and 16,000 ticks total
were used in the main test. Specify these flags explicitly because the
historical command-line defaults below are different.

## Digital active search

One 26-cube free drop, continuous state and one prompt at a time. Use the
[simulation setup](../../README.md#setup) and the local course URDF, OpenCV and
PyAV. Each output directory must be new. See the [hardware handoff](SIM2REAL.md)
before attempting to port any actions.

```powershell
$root = "runs/arithmetic/reproduce"
.venv/Scripts/python.exe -B -m track1.arithmetic.check_active
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout loose --method active --seeds 402 --render --out "$root/demo"
.venv/Scripts/python.exe -B -m track1.arithmetic.series --method explore --first 510 --count 10 --probes 8 --out "$root/baseline"
.venv/Scripts/python.exe -B -m track1.arithmetic.series --method active --first 510 --count 10 --probes 8 --out "$root/active"
.venv/Scripts/python.exe -B -m track1.arithmetic.compare "$root/baseline" "$root/active" --csv "$root/summary.csv"
```

The active policy uses digital output by default. Request `--output digital`
explicitly with older session methods. The batch runner always uses digital
answers. A correct submission requires the exact mappings for every requested
letter, the reconstructed expression and the computed integer. A rejection or
timeout ends the episode. Digital mode removes answer slots and the physical
inventory restriction. The optional `--output physical` path uses the previous
scorer and an experimental relay and turning routine in turning.py.

Each active decision compares unseen or opposite face coverage from four
paired wrist poses with inspecting a block or moving an obstruction.
decision.py estimates visibility from calibrated rays and closing clearance
from detected neighbors. It ranks actions by heuristic gain divided by
estimated ticks times one plus twice the risk. Higher gain favors missing
letters, opening a blocked grasp and seeing the reverse of a known target.
Scores are priorities, not calibrated probabilities. active.py refreshes
observations after motion and matches nearby, similarly oriented faces.
Evidence for a correspondence comes from opposite faces, including two views
of an unchanged candidate, or a physical in-hand observation. A remembered
position alone cannot answer a prompt.

The default is eight search manipulations per prompt, at most two additional
view actions beyond that number, and 16,000 total ticks at 30 Hz. A view
visits one pose with both wrists and returns. A check of a candidate with an
unprinted top can require two in-hand views. Compare first-answer time and
sequence time separately. The comparison script charges unsuccessful first
answers the full deadline in its capped-time metrics. All elapsed times in
the policy experiments are simulated motion times.

### Free-drop development variants

Use the same session runner. The following controllers compose one change
at a time and use digital output. See the
[development log](../../worklog/2026-12-15-retrieval.md) for budgets and seeds.

* `fusion` fits partly covered square tops and projects blank-top side faces
  into each wrist. A uniform side votes for a perpendicular grasp axis.
* `adaptive` uses shorter holds and skips a redundant in-hand view after
  a high-confidence side reading.
* `selective` can make a short clearing motion above the tabletop.
* `tracked` associates nearby detections using location and paint after a pick.
* `retrieval` spaces out repeat surveys and can draw an outlying cube inward.
* `persistent` matches displaced landings, tracks partial letters, reserves
  perimeter staging space and considers approaches out to 368 mm.
* `access` can move a known neighbor to open a grip on an unread candidate.
* `border` adds a near-edge wrist view. `sweep` also tries low pushes.
  `reserve` delays the boundary scan. `tempo` reduces the settled holds
  and `parallax` adds an orientation vote from oblique views in the front
  image. These are development variants.
* `catalogue` uses the access motion model and treats all unrecorded
  letters as targets during planning. It still submits each answer as soon
  as the requested pairs are known. `--method access --ordering gain` keeps
  the prompt but ranks by gain alone with cost-aware tie breaking.

Use `--audit` only for offline failure analysis. It stores separate evaluator
snapshots under `episodes[].evaluator` indexed into the event log. The policy
never receives them. Keep the force, placement and camera limitations in
[SIM2REAL.md](SIM2REAL.md) in mind when interpreting a replay.

## Target-directed exploration

Use the project setup, OpenCV and optional PyAV recording dependencies listed under the continuous demo. The default controller is unchanged. Select `--layout loose --method explore` for target-directed search or `--method coverage` to remove the preference for requested letters while keeping the same motions and eight-attempt budget.

```powershell
$root = "runs/arithmetic/integrated"
.venv/Scripts/python.exe -B -m track1.arithmetic.check_explore
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout loose --method explore --seeds 300 --render --out "$root/targeted-replay"
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout loose --method explore --seeds 300 301 302 303 304 --out "$root/dev"
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout loose --method planned --seeds 400 401 402 403 404 --out "$root/prior-fresh"
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout loose --method coverage --seeds 400 401 402 403 404 --out "$root/coverage"
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout loose --method explore --seeds 400 401 402 403 404 --out "$root/focus"
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout loose --method explore --probes 16 --seeds 400 403 401 402 404 --out "$root/extended"
.venv/Scripts/python.exe -B -m track1.arithmetic.explore_report "$root/prior-fresh" "$root/coverage" "$root/focus" "$root/extended"
```

**Inputs and actions.** The explorer in `explore.py` uses front and wrist RGB, joint feedback, calibration and the current word. The first survey visits four poses, then three poses per rescan. `explore_vision.py` fits square top outlines in seven calibrated paint bands, estimates support height from apparent size and projects hypothetical vertical faces into both wrist images. Single-view sightings influence priority only. Two-view matches can enter memory directly. Paint alone never identifies a letter.

**Search.** The utility is a hand-set ranking score. A missing letter gets 8 points, a possible reverse mark gets 1, an unmarked candidate gets 0.6 and an unrelated known letter gets 0. An extra layer adds 0.48, each nearby candidate adds 0.07, and proximity to a wrist sighting of a requested letter adds up to 2.5 within 68 mm. Divide by 594 ticks for one in-hand view or 698 for two and by one plus twice the jaw interference score, then subtract 0.0001 times reach in metres. This is a heuristic, with no calibrated success probabilities. The generic coverage control ignores proximity to requested letters and skips already known letters on the first layer. Both controls reject unreachable inverse kinematics solutions, check up to four pinch headings per arm, and prefer leaving observed side prints exposed. Scan and failed-grasp costs enter the measured time.

**Execution.** Either arm can hold the cube. The other wrist reads its underside or two opposite side prints. Disagreeing silhouette and perspective fits cause abstention, as does a paint mismatch between an overhead glyph and its in-hand reverse. The controller tries an empty location near the holding arm, otherwise returning the cube to its source. A staging check measures local occupancy only. It cannot guarantee identity. A visited location can be reconsidered when its height or top print changes. The policy stops after the configured number of attempts per word, when candidates run out or at the original session timeout. Once all letters are known, it calls the existing answer planner and physical scorer. There is no separate sorting phase.

**Evaluation.** Only the scorer and offline report use the true correspondence table. The report checks seed, prompt list, layout and initial RGB hash. It counts distinct correct first-word associations per seed, including those known at 120 simulated seconds, and lists actual elapsed seconds over all attempts. These intermediate measures are separate from a physically accepted answer. The method is sensitive to occlusion, the simulated palette, partial outlines and grasp clearance. The grasp itself still expects an approximately horizontal top surface.

## Continuous dual-arm demo

Each attempt in `session.py` drops 26 cubes once, surveys them, then handles one word at a time in the same physics scene. Use the [project setup](../../README.md#setup) with the local course URDF and meshes. The new runner uses OpenCV. Recording also needs PyAV with libx264. Choose a fresh output root. Existing directories are protected from overwrite.

```powershell
.venv/Scripts/python.exe -m pip install opencv-python==5.1.0.95 av==19.0.2
$root = "runs/arithmetic/integrated"
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout side --seeds 0 --render --out "$root/demo"
.venv/Scripts/python.exe -B -m track1.arithmetic.check
foreach ($method in 'planned','rebuild','forget') {
    .venv/Scripts/python.exe -B -m track1.arithmetic.session --layout edge --seeds 300 301 302 303 304 --method $method --out "$root/final-$method"
}
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout side --seeds 2 0 1 3 4 --out "$root/side-retry"
.venv/Scripts/python.exe -B -m track1.arithmetic.session --layout loose --seeds 300 301 302 303 304 --out "$root/loose-retry"
```

The MP4 and answer stills live in `demo/replay/`. Each command writes an episode list in `metrics.json` with seed, initial front RGB digest, events, question records, results and elapsed time. Compare matching seed and image hashes. Time includes the drop, survey, manipulation and acceptance periods. Failed episodes count against completion and retain their actual elapsed time. Report matched successful times separately. Recording affects wall time. The player accelerates manipulation 6×, slows the drop and holds selected frames. The measured clock always advances by one tick per control step.

**Layouts.** All use the dual camera calibration and arm conventions below. The two purple answer centres in the right arm frame are (304, 18) and (304, 87) mm. The numbered storage sites in `session_env.py` carry no identity information. The three layouts serve different tests.

* `edge` releases H, U, N, T, I and E at shuffled near-edge sites with small random position and angle offsets. Two nearby pairs of reverse-up blocks fall into stacks. X and P supply 7 and 1 in random order. D and F supply 3 and 5 with 5 on top. The stack locations are swapped randomly. Sixteen other cubes fall together with arbitrary yaw, tilts and quarter turns. The setup deliberately makes the vocabulary and answer inventory accessible.
* `side` moves E to a horizontal printed orientation on two supports above the table, visible to the two wrist cameras from opposite directions. The other five letters are shuffled and fourteen other cubes fall freely. These are controlled starts for HUNT, HINT and TENT. Changing `--words` can produce a physically inaccessible problem even if the alphabet contains the answer.
* `loose` retains the unrestricted 26-body drop. No filtering, reorientation or reset follows settling. The current primitives require a nearly level visible top for a grasp and an upright, already exposed digit for placement. They do not solve general bin picking or arbitrary in-hand rotation.

**Decision loop.** The survey uses the existing two-view matcher. The policy sees RGB, joint state, nominal calibration and the current word. It keeps paired letters and symbols across submissions. After each pickup it reads the overhead view again. For a missing letter it first seeks a reachable printed top. With no such top, it retries the survey once per word with a 0.06 rad right pan change (178 ticks) before considering an exposed blocker. This rule uses a cheaper action first and does not estimate observation probabilities. No separate sorting stage runs.

A 588-tick in-hand inspection returns the cube with the original face up. A transfer takes 445 ticks. For visible digits, a shortest-path search minimizes transfer ticks to the current display with distance breaking ties. The planner retains correct slots, treats unknown lower faces as occupied, and recomputes after every transfer. A useful exposed digit can move straight into its answer slot while uncovering another. The search only covers observed states and does not optimize future words. `rebuild` uses the same memory but empties the display when space allows. `forget` uses the same placement search but clears associations between prompts.

**Scoring.** A single attempt has 16,000 control ticks at 30 Hz and at most 24 decisions per prompt. Only the task generator and scorer read the true reverse labels and simulated object state. Both arms must be parked for 15 consecutive acceptance ticks. The original arithmetic slot predicate checks the correct, upright reverse face, location within 12 mm, stability, table contact, clearance from all four jaws and any unused slot. The first rejected submission, timeout or motion error ends the episode. No simulator pose changes occur after spawning. The recorder overview is for presentation only.

See the [repository setup](../../README.md#setup) for the virtual environment, course URDF and meshes. Choose a fresh output directory per command. The [original eight-block board](#original-board) and [dual-arm pile experiments](#dual-arm-pile-experiments) run independently.

## Dual-arm pile experiments

The following commands cover separate perception and manipulation trials. The scored eight-block arithmetic environment still runs independently. Use the project environment and a fresh output root. Only the camera survey needs OpenCV.

```powershell
.venv/Scripts/python.exe -m pip install opencv-python==5.1.0.95
$root = "runs/arithmetic/dec15"
$seeds = 200..219
.venv/Scripts/python.exe -B -m track1.arithmetic.pile --out "$root/heap"
.venv/Scripts/python.exe -B -m track1.arithmetic.scan --seeds $seeds --out "$root/final-scan"
.venv/Scripts/python.exe -B -m track1.arithmetic.pile_pick --seeds $seeds --record 200 201 202 203 204 --out "$root/grasp"
.venv/Scripts/python.exe -B -m track1.arithmetic.inspect_air --seed 1 --render --out "$root/fixed"
.venv/Scripts/python.exe -B -m track1.arithmetic.inspect_air --seed 1 --shuffle --render --out "$root/mixed"
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --methods planned --words HUNT --seeds 0 --out "$root/regression"
```

* `bench.py` uses two simulated SO-101 arms, 358 mm apart. Positions are in the right base frame. Commands are 12 absolute joint targets in radians, left then right, at 30 Hz. The 4,000-tick cap bounds individual trials. The overview camera only records replays. Wrist views use the course URDF mounts. The front pinhole looks down from (260, 197, 407) mm with +x down the image and +y to the right. Camera distortion, calibration errors and the four cylindrical props remain unmodelled.
* `pile.py` releases four staggered layers of 8, 7, 6 and 5 bodies, uniformly permuting the 26 letters. The 57 mm pitch, jitter and heights from 55 to 220 mm avoid overlaps at spawn. A random quarter turn, yaw and up to 0.24 rad per horizontal tilt axis precede gravity. No walls, sorting, rejection or pose correction follow. Measure after 120–240 ticks with 15 consecutive ticks under 15 mm/s and 0.20 rad/s. The drop log records the initial and final transforms for audit. Physics may vary across processes and hardware.
* `scan.py` moves the wrists together for 90 ticks. On the same scene, it detects quadrilaterals in each RGB view, rectifies print, matches four rotations and rejects low margins. For opposite wrist detections, estimate each cube centre from a known-size square, camera calibration, joints and forward kinematics. Accept a unique letter/symbol association only if centres agree within 20 mm, inward normals have dot product below −0.90 and normalized paint vectors differ by less than 0.16. No hidden key enters recognition. The scorer separately checks the closest projected facing print centre within 6 px and the expected glyph. Only the scorer uses object IDs to count distinct blocks. Cyan outlines passed this check. Red outlines failed. The overlay uses `*` and `/` for × and ÷.
* `pile_pick.py` separately drops a pile and uses front RGB to choose one reachable, nearly level printed face. It fits yaw and discrete support height from apparent size, prioritizing upper layers and then proximity and reading quality. The right gripper lifts and shows the underside to the left camera. Count the attempt only if both reads match the continuously held block, both fingers maintain contact throughout presentation and the observer touches neither a block nor the other arm at control samples. Stop at the read. Side and tilted landings stay in the scene. This primitive cannot yet grasp arbitrary tilted faces.
* `inspect_air.py` isolates a single cube, upright with zero yaw at (215, 135) mm plus independent uniform ±10 mm offsets. The read uses only wrist RGB with a known print orientation. The return must restore a stationary, upright, table-supported cube within 12 mm. Grip must persist on both legs of the presentation. Two runs use identical starts and change only reverse labels. The × and ÷ shapes are drawn explicitly because the bundled font returned identical missing glyphs.
* Each run writes `metrics.json`. Scan output includes per-view detections, paired faces and totals. To compare camera subsets, union the correct block IDs per scene before summing. Use seed-disjoint trials to assess changes. A block with a visible digit still has an unknown letter until successfully paired. Scoring data must never enter the planner.

## Original board

See the [timed trials](../../worklog/results/2026-12-14-arithmetic.csv) and the [repository setup](../../README.md#setup). Use the local course URDF and meshes with the project Python environment. The physical evaluator needs SAPIEN offscreen rendering. No training or checkpoint is required.

Run from the repository root in PowerShell.

```powershell
.venv/Scripts/python.exe -B -m track1.arithmetic.check
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --methods planned greedy --seeds 0 1 2 --render --out runs/arithmetic/timed
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --methods planned greedy --mapping shuffle --budget 24000 --seeds 0 1 2 --out runs/arithmetic/shuffle1
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --suite add --budget 24000 --seeds 0 1 --out runs/arithmetic/plus
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --suite compare --budget 24000 --seeds 0 1 --out runs/arithmetic/bool
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --methods planned greedy memoryless exhaustive lazy oracle --seeds 0 --out runs/arithmetic/final-words
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --letters ELFAIBCT --words ELF --seeds 3 --out runs/arithmetic/equality
```

The last command supplies a custom set and asks whether 4 equals 5. Override either the eight distinct uppercase letters or the prompt sequence with `--letters` or `--words`. Repeat prompts to test reuse. Use `--verbose` for moves, `--blur 1.2` to stress both cameras, and `--render` to record the first method and seed. The GIF plays at 8×. Media and full logs stay under the local ignored `runs/` tree.

## Episode contract

* The right arm uses six absolute joint targets in radians following the course URDF. Control is at 30 Hz, with eight 240 Hz physics substeps per target and a 0.48 N·m gripper torque cap. The base is the origin. Positive x extends onto the table, positive y points left from the arm and right in the simulated front image. See `XY` for exact cell centers in metres.
* By default each reset shuffles eight letter-up cubes into two fixed rows of four. The two orange slots hold a left-aligned answer. The intervening unmarked space is for turning a cube. The layout experiments below vary these starts. All blocks use 30 mm cube collisions, including the operators depicted on cylinders in the course photos.
* The reset and step calls follow the spelling environment. A separate `submit()` action checks an answer and advances the prompt without resetting the physics or clock. A wrong submission ends the sequence. The evaluation runner also stops on perception or motion failure and counts the remaining prompts as missed. A global tick limit truncates execution (48,000 by default). A submission must finish before truncation.
* Each result must be correct for 15 consecutive control steps with the arm parked (maximum joint deviation under 0.08 rad). Each intended digit must be reverse-side up, in table contact, free of finger contact, within 12 mm and upright within the 20° alignment and 8° tilt bounds. Linear and angular speeds must be below 15 mm/s and 0.20 rad/s. An unused answer slot must be clear.
* The decoder accepts a decimal integer or two nonnegative integers separated by one of `+ - × ÷ > =`. Division must be exact. A comparison returns 0 or 1. Decode repeated letters as often as needed. Answer digits require distinct physical blocks, including repeated digits. Restrict sequences to results from 0 to 99 that the actual inventory can form. Shuffle mode permutes the selected reverse labels, rejects the unchanged mapping and resamples for feasibility. This samples a constrained set of problems.
* `env.py` alone generates the hidden world and judges the physical answer. `motion.py` uses calibrated 640 × 480 front and wrist RGB, joint feedback, and learned-by-observation cell contents. The reader compares ink against the rendering font, tracks which side faces up from the motion history, and checks occupancy and printed faces after each complete action. The flip uses two lateral pinches with a 68° commanded tilt and gravity-assisted release. Regrasp of the blank intermediate side uses a calibrated fixed landing point. No block pose is set by the controller. Transfers use the spelling controller's guarded CameraStack motion.
* `planner.py` receives one word and current visible symbols. Only the oracle is handed the key. Knowledge is attached to a cell, transferred with each object and reversed on a verified flip. Decisions depend on the present prompt and retained experience. The agent has no next-prompt preview. Unknown answer digits are searched in spatial order. With all required digits exposed, a shortest-path search assigns visible digits, clears blockers and handles slot swaps. Each transfer costs 400 nominal ticks with distance breaking ties. This approximates current placement cost and does not optimize the whole future sequence.
* `metrics.json` includes the starting RGB digest, scoring key for audit, each observed action, per-prompt answer, elapsed steps, cumulative counters, memory, final status, grasp attempts, completed flips and transfers, and gripper travel from joint FK. Time to compare is `elapsed_sim_s`. `planning_s` measures high-level decision calls only. `wall_s` includes execution and frame capture, excluding final GIF encoding. The CLI prints success across all attempts, then mean times over seeds completed by every selected method. Compare methods on identical seeds, inventory, words, mapping condition and budget. Never give the metrics file to the policy.

## Layout and pickup order experiments

Run from the same root and use fresh output directories. The three paired batches compare greedy placement, the original placement search and the new pickup order on identical images and mappings.

```powershell
foreach ($layout in 'grid','scatter','occupied','crowded') {
    .venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --layout $layout --seeds 0 1 2 --methods planned greedy --out "runs/arithmetic/difficulty/verified-$layout"
}
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --layout pairs --methods clearance planned greedy --seeds 0 1 2 --out runs/arithmetic/difficulty/pairs
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --layout pairs --methods clearance planned greedy --mapping shuffle --seeds 0 1 2 --out runs/arithmetic/difficulty/pairs-shuffle
.venv/Scripts/python.exe -B -m track1.arithmetic.evaluate --layout pairs --methods clearance planned greedy --seeds 100 101 102 --render --out runs/arithmetic/difficulty/pairs-new
```

* `grid` keeps the original cell centers. `scatter` adds independent uniform offsets of ±5 mm per axis and ±6° yaw. `occupied` moves two random starting blocks to the answer slots, leaving two storage cells vacant. `crowded` combines both changes. `pairs` samples four gaps of 49–51 mm center to center along y, in place of the original 62 mm pitch within each pair. The cells and printed faces stay identifiable. The turn area starts empty. A separate random stream keeps layout perturbations independent of the hidden mapping.
* All controllers now check the measured front RGB centers before starting a flip. A neighbor less than 33 mm away along x and 0–59 mm in the positive y direction can interfere with the moving jaw. A perpendicular pick and placement back at the nominal center can restore room. This counts as a transfer with identical source and destination and `reseat: true` in the event record. The arm stops if that correction fails.
* `--methods clearance` uses the same placement search as `planned`. It checks whether an unseen blocker can be inspected first because it is also a required letter or an untested candidate during a digit search. If that flip is clear, it changes the order. Otherwise it uses the same repositioning action as the other methods. It has no access to the scoring key or later prompts. The local clearance test only models the calibrated lateral pinch.
* `track1.arithmetic.check` also compares the orderings on 100 seeds per mapping with perfect observations and exact placements. Its cost estimate uses 1,048 ticks per flip and 400 per transfer. Only `track1.arithmetic.evaluate` measures simulated arm time. See the [layout experiment](../../worklog/results/2026-12-14-arithmetic-layouts.csv).
