"""Compare initial spelling plans under sensor blur on fixed anagram scenes."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image

from track1.front_policy import front_calibration
from .env import SpellConfig, SpellEnv
from .policy import Reader, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    config = SpellConfig(scatter=True, yaw_deg=35, max_steps=1400)
    classic = SpellEnv("anagram", config, render_mode="rgb_array")
    try:
        classic.reset(seed=3008)
        Image.fromarray(classic.render()).save(out / "classic.png")
    finally:
        classic.close()

    env = SpellEnv("anagram", replace(config, blocks="course"), render_mode="rgb_array")
    try:
        reader = Reader(*front_calibration(env), "course")
        results = []
        for blur in (0., .9, 1.2, 1.6, 2., 2.5, 3.):
            env.config = replace(env.config, blur_px=blur)
            counts = Counter()
            for seed in range(3008, 3040):
                obs, _ = env.reset(seed=seed)
                if seed == 3008:
                    views = env.render_cameras("front", "wrist")
                    if blur == 0:
                        sharp = views
                    else:
                        for name, frame in views.items():
                            assert not np.array_equal(frame, sharp[name]), name
                    rgb = views["front"]
                    Image.fromarray(rgb).save(out / f"course-{blur:.1f}.png")
                else:
                    rgb = env.render()
                plan = decode(reader.detect(rgb), obs["prompt"])
                # Ground truth is used only after planning.
                source = sorted(env.start, key=lambda k: env.start[k][1])
                truth = env.word, tuple(source.index(k) for k in env.word)
                outcome = "correct" if plan == truth else "reject" if plan is None else "wrong"
                counts[outcome] += 1
                results.append(dict(seed=seed, blur_px=blur, truth=truth, plan=plan, outcome=outcome))
            print(blur, dict(counts), flush=True)
        (out / "plans.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    main()
