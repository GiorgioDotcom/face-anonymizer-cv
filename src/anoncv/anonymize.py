"""The anonymisation step: hide every detected face.

Three methods compared in the report:
- gaussian: strong blur, kernel proportional to the face size (a fixed small kernel leaves
  large faces recognisable);
- pixelate: downscale to a few blocks and upscale with nearest neighbour;
- fill: solid colour, the only one with zero residual information.
An elliptical mask follows the face shape, so less background is destroyed than with a rectangle.
"""

import cv2
import numpy as np


def _int_box(box, img_shape) -> tuple[int, int, int, int]:
    h, w = img_shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)


def region_mask(roi_shape: tuple, shape: str = "ellipse") -> np.ndarray:
    """Boolean mask of the area to hide inside a box: full rectangle or inscribed ellipse."""
    h, w = roi_shape[:2]
    if shape == "rect":
        return np.ones((h, w), dtype=bool)
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (max(w // 2, 1), max(h // 2, 1)), 0, 0, 360, 255, -1)
    return m > 0


def obfuscate(roi: np.ndarray, method: str = "gaussian", kernel_frac: float = 0.5, blocks: int = 8) -> np.ndarray:
    """Return a hidden version of a face crop (same size)."""
    h, w = roi.shape[:2]
    if method == "gaussian":
        k = max(3, int(max(h, w) * kernel_frac) | 1)  # odd kernel, at least 3
        return cv2.GaussianBlur(roi, (k, k), 0)
    if method == "pixelate":
        small = cv2.resize(roi, (min(blocks, w), min(blocks, h)), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if method == "fill":
        return np.zeros_like(roi)
    raise ValueError(method)


def anonymization_mask(img_shape: tuple, boxes: np.ndarray, shape: str = "ellipse") -> np.ndarray:
    """Boolean mask of every pixel the anonymiser hides (used by the coverage metric too)."""
    mask = np.zeros(img_shape[:2], dtype=bool)
    for box in np.asarray(boxes).reshape(-1, 4):
        x1, y1, x2, y2 = _int_box(box, img_shape)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] |= region_mask((y2 - y1, x2 - x1), shape)
    return mask


def anonymize(img: np.ndarray, boxes: np.ndarray, cfg: dict) -> np.ndarray:
    """Hide every box in a copy of the image."""
    a = cfg["anonymization"]
    out = img.copy()
    for box in np.asarray(boxes).reshape(-1, 4):
        x1, y1, x2, y2 = _int_box(box, img.shape)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = out[y1:y2, x1:x2]
        hidden = obfuscate(roi, a["method"], a["blur_kernel_frac"], a["pixel_blocks"])
        m = region_mask(roi.shape, a["shape"])
        roi[m] = hidden[m]
    return out
