"""Aligned-reference surface inspection baseline."""
import cv2
import numpy as np

def detect(reference, sample, threshold=25):
    if reference.shape != sample.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("Images must be aligned RGB images of identical dimensions.")
    if not 1 <= threshold <= 255:
        raise ValueError("Threshold must be between 1 and 255.")
    delta = cv2.absdiff(reference, sample).max(axis=2)
    mask = (delta >= threshold).astype(np.uint8) * 255
    heat = cv2.cvtColor(cv2.applyColorMap(delta, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return mask, heat, float(np.mean(mask > 0))
