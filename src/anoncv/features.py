"""Handcrafted features (classical branch).

HOG describes the face SHAPE through local gradient orientations (eyes, nose, jaw contours):
it is the feature of our classical detector (dispensa cap. 30, lab inria of the course).
"""

import cv2
import numpy as np


def hog_descriptor(cfg: dict) -> cv2.HOGDescriptor:
    """HOG with a square window: faces are roughly as wide as tall."""
    h = cfg["classical"]["hog"]
    return cv2.HOGDescriptor(tuple(h["win_size"]), tuple(h["block_size"]), tuple(h["block_stride"]),
                             tuple(h["cell_size"]), h["nbins"])


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def extract_hog(patch: np.ndarray, hog: cv2.HOGDescriptor) -> np.ndarray:
    """HOG vector of a patch (BGR or gray), resized to the detector window if needed."""
    gray = to_gray(patch)
    if gray.shape[::-1] != hog.winSize:
        gray = cv2.resize(gray, hog.winSize)
    return hog.compute(gray).ravel()
