# Finding buried letters, 15 December 2026

Base 16dfebc plus the free-drop variants in this change. Same installation,
versions and digital acceptance rule as the [pilot](2026-12-15-active.md).
All entries below are development trials on loose piles. No training, scoring
signals or hidden letters in the policy. Simulation time includes the drop.
16,000 control ticks for the whole sequence. Complete means three accepted
answers, with the same scene, memory and clock. Local outputs are under
`runs/arithmetic/overnight` and intentionally excluded from Git.

## Reproduction

```powershell
$python = ".venv/Scripts/python.exe"
$root = "runs/arithmetic/repeat-retrieval"
& $python -B -m track1.arithmetic.check_active
& $python -B -m track1.arithmetic.diagnose "$root/observations" --collect
& $python -B -m track1.arithmetic.series --method persistent --first 600 --count 20 --probes 40 --audit --out "$root/persistent-dev"
& $python -B -m track1.arithmetic.series --method retrieval --first 600 --count 20 --probes 40 --audit --out "$root/retrieve-dev"
& $python -B -m track1.arithmetic.compare "$root/retrieve-dev" "$root/persistent-dev"
```

Use a fresh root. Run one renderer at a time. The retrieval run resumed at
seed 614 after a Vulkan device loss. The runner retains each logged attempt
and restarts at the first unlogged seed.

## Diagnostics

The initial RGB benchmark covers 300–304, 400–404, 510–519 and 600–619.
Of 1,040 blocks, 837 had a nearly level upper face. On the 488 with blank
tops, localization within 5 mm rose from 324 to 422, and at least one
correct side reading from 168 to 239. Across all level blocks localization
rose from 543 to 657. Unmatched proposals rose from 33 to 41. These are
partial face fits alone versus the prior detector, before adding fallback
detections. The comparison uses evaluator poses only for scoring. One
object moved over 5 mm during the surveys.

## HUNT, HINT and TENT on 600–619

| Output | Policy | Picks or clearing attempts per prompt | Correct HUNT pairs /80 | HUNT /20 | Complete /20 |
|---|---|---:|---:|---:|---:|
| adaptive-dev | adaptive | 22 | 54 | 4 | 2 |
| selective-dev | selective | 22 | 57 | 5 | 1 |
| tracks-dev | tracked | 32 | 64 | 7 | 4 |
| retrieve-dev | retrieval | 40 | 68 | 10 | 4 |
| persistent-dev | persistent | 40 | 72 | 13 | 10 |

Budgets differ across rows. The last two use the same limits. Mean time to
the full sequence, charging the entire 533.33 seconds on failure, fell from
491.8 to 428.9 s across those two runs. Many changes interact. An earlier
failure trace showed repeated reads of a single object, including just after
an unexpectedly long release displacement. The policy now checks a larger
area around predicted landings and can set aside a partially read non-target
until a later prompt. The controller can still lose an object that moves
outside the camera view. See [hardware gaps](../track1/arithmetic/SIM2REAL.md).

## Controller selection on 620–659

Use the command above with `--first 620 --count 40 --probes 40 --audit`
and the named method. Directories are `<method>-validation`. The renderer
stopped several times and on one occasion hung after reporting device loss.
The batch now supports `--resume` with identical settings. The access series
resumed from 643. The log files include every renderer retry.

| Method | HUNT /40 | Complete /40 | HUNT pairs /160 | Mean s to complete with deadline penalty |
|---|---:|---:|---:|---:|
| persistent | 24 | 16 | 138 | 468.24 |
| access | 26 | 19 | 144 | 472.44 |
| border | 21 | 15 | 136 | 486.76 |
| sweep | 23 | 17 | 140 | 476.33 |
| tempo | 20 | 17 | 137 | 472.66 |
| parallax | 25 | 16 | 141 | 459.19 |

Access is the primary controller. It completed the most sequences and had
zero incorrect final memory entries in this development set. Versus
persistent it won five starts and lost two. This small comparison does
not establish a speedup. Border adds a wrist survey outside the fixed
overhead frame, sweep adds directed low pushes, tempo uses shorter holds
with a later boundary survey, and parallax also uses oblique top-camera
evidence for the grasp axis. These were experiments. Keep the regular
timings and the original three search actions plus perimeter recovery.

At 06:30 GMT+8, before reading the held-out outcomes, freeze access on
1000–1119. Primary endpoint is complete sequences in 16,000 ticks with 40
manipulations per question. Compare legacy explore and access ordered by
gain alone (same candidate filters, original ordering breaks equal gains).
For speed charge failures 16,000 ticks. Also compare the shorter 16-action
budget with explore on the same starts. Match the seed and initial RGB
hashes before scoring. Include all starts and report the first word
separately. Do not tune on these starts.
