"""Front RGB seam measurement and short side pushes for the small triangle fixture."""
import numpy as np


def seam_pixels(rgb, *, cropped=False):
    # Central rows of the known assembly area, away from the thin corners.
    r, g, b = (rgb if cropped else rgb[236:254, 275:365]).astype(float).transpose(2, 0, 1)
    red = (r > 65) & (r > 1.6 * np.maximum(g, b))
    green = (g > 65) & (g > 1.2 * np.maximum(r, b))
    widths = []
    for left, right in zip(red, green):
        if left.sum() >= 4 and right.sum() >= 4:
            widths.append(np.flatnonzero(right)[0] - np.flatnonzero(left)[-1] - 1)
    if len(widths) < 10 or np.ptp(widths) > 3:
        return None
    return float(np.mean(widths))


def next_stop(history, stop_mm):
    width = history[-1]
    if width is None or not 1.0 <= width <= 10:
        return None
    if len(history) > 1 and width >= history[-2] - .25:
        return None
    return stop_mm + 1 if stop_mm < 164 else None


def stroke(stop_mm):
    for mm in range(114, 146, 2):
        yield mm / 1000, 3
    for mm in range(146, stop_mm + 1):
        yield mm / 1000, 2
    for mm in range(stop_mm - 1, stop_mm - 6, -1):
        yield mm / 1000, 3
    yield .112, 22


def register(rgb):
    """Correct small image translations using the fixture's dark T marking."""
    dark = rgb.max(axis=2) < 100
    rows = np.flatnonzero(dark[174:194, 280:330].mean(axis=1) > .8)
    if len(rows) < 6:
        return rgb
    dy = int(rows[0]) - 5
    cols = np.flatnonzero(dark[197+dy:204+dy, 248:280].mean(axis=0) > .5)
    if not 9 <= len(cols) <= 14:
        return rgb
    dx = int(cols[0]) - 11
    if max(abs(dx), abs(dy)) > 3:
        return rgb
    return np.roll(rgb, (-dy, -dx), (0, 1))
