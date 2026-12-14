# Stack V2 recording · December 14

Base d1943ca plus the recorder, launcher, release confirmation and test changes.
[Operator card](stack-v2/quickstart.md) · [V2 archive, environment and recording provenance](2026-12-14-stack-v2.md)

From repository root in the embodied-geometry environment with ZIP and DATA as in the V2 notes:

```sh
PYTHONPATH=. STACK_TEST_PACED=1 python worklog/stack-v2/record_check.py "$ZIP" "$DATA"
PYTHONPATH=. python worklog/stack-v2/record_check.py "$ZIP" "$DATA"
```

Tested the actual V2 file adapter on Apple Silicon. Simulated operation events and
feedback, three fixed synthetic starts as in check.py, and 30 paired frames from
the first front and wrist demonstration videos for the recording path. No robot,
serial, GUI or physical camera access. The paced test used a minimum 1/30 second
per tick, so planner latency can extend total time. Both MP4 streams decoded
390/390 matched frames with 390 state rows. Overload deliberately exceeds real
time and drops paired video samples while retaining state rows. Checked Stop,
error, interrupted session, no video, no episode on Check and manual labels.
Outputs are local in runs/lab-test-* only. The release threshold uses jaw
percentages in V2, radians in simulation. Previous inspection and control
checks passed. Rerun ready and verify on the lab machine. No physical success
measurement is implied.
