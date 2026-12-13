#!/bin/sh
# Run from the repository root in a NumPy/SciPy/PyArrow/PyAV environment.
set -eu
root=${1:?path to eai/stack}
out=${2:?new output directory}
[ ! -e "$out" ] || { echo "Choose a new output directory" >&2; exit 1; }
export PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}"
python -m track1.stack_demos "$root" "$out"
for camera in front wrist; do
  python -m track1.stack_demos "$root" "$out" --camera "$camera"
done
python -m track1.stack_front "$root" "$out"
python -m track1.stack_wrist "$root" "$out"
python -m track1.stack_grasp "$out"
python -m track1.stack_replay "$root" "$out"
python worklog/stack-calibration/replay_checks.py "$root" "$out"
