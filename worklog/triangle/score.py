import numpy as np, sys, json, csv
from pathlib import Path
from track1.arm_spec import SWAP_PARK
root = Path('runs/triangle')

def score(frame):
    pos, joints, still, count, fault = frame
    a, b = [np.array(pos[c]) for c in ('red', 'green')]
    u = a[3:] / np.linalg.norm(a[3:])
    v = -b[3:] / np.linalg.norm(b[3:])
    n = np.array([-u[1], u[0]])
    angle = np.rad2deg(np.arccos(np.clip(u @ v, -1, 1)))
    dist = (a[:2] - b[:2]) * 1000
    shift = abs(u @ dist)
    gaps = [(dist + t * (u - v)) @ n for t in (-20.5, 20.5)]
    gap = np.mean(np.abs(gaps))
    ok = bool(still and (not fault) and (count == 2) and (np.max(abs(SWAP_PARK - joints)) < 0.025) and (gap <= 3) and (shift <= 4) and (angle <= 5) and (min(gaps) >= -0.5))
    return (ok, round(gap, 2), round(shift, 2), round(angle, 2))
for arg in sys.argv[1:]:
    rows = []
    for row in map(json.loads, (root / (arg + '.jsonl')).open()):
        tail = row['trace'][-30:]
        result = score(tail[-1])
        # Right-arm sweep begins after 695 ticks in the push sequence.
        scrape = 'readings' in row and bool(row['readings']) and any(
            tick >= 695 and 'table' in pair for tick, pair in row['hits'])
        rows.append([row['seed'], not scrape and len(tail) == 30 and all((score(t)[0] for t in tail)), tail[-1][3], *result[1:]])
    print(arg, len(rows), sum((x[1] for x in rows)))
    with (root / (arg + '.csv')).open('w') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'pass', 'lifted', 'gap_mm', 'offset_mm', 'angle_deg'])
        w.writerows(rows)
