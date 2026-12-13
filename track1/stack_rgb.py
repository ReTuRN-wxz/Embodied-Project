"""Shared geometry for 640x480 front and wrist frames in the course videos."""
import numpy as np
from scipy.ndimage import label


def cube_features(rgb):
    """Summarize the largest connected red and green areas in a 640x480 frame."""
    if rgb.shape != (480, 640, 3):
        raise ValueError("Expected a 640 by 480 RGB frame")
    red, green, blue = rgb[::3, ::3].astype(np.int16).transpose(2, 0, 1)
    values = []
    for mask in ((red > 65) & (red > 1.8*green) & (red > 1.8*blue),
                 (green > 65) & (green > 1.12*np.maximum(red, blue)) &
                 (green >= np.maximum(red, blue)+18)):
        components, n = label(mask, np.ones((3, 3)))
        if not n:
            values.extend([0, -1, -1, 0, 0])
            continue
        largest = np.argmax(np.bincount(components.ravel())[1:]) + 1
        y, x = np.where(components == largest)
        values.extend([len(x)*9, x.mean()*3, y.mean()*3, np.ptp(x)*3, np.ptp(y)*3])
    return np.asarray(values)
