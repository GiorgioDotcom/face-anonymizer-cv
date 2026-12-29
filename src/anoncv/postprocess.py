"""After the detector: remove duplicates, enlarge boxes, stabilise boxes over video frames.

Course reference: dispensa cap. 15 (IoU, NMS).
"""

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over Union of two boxes (x1, y1, x2, y2)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in `a` (N, 4) against every box in `b` (M, 4), vectorised: (N, M)."""
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(axis=2)
    area_a, area_b = (a[:, 2:] - a[:, :2]).prod(axis=1), (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.4) -> list[int]:
    """Greedy Non-Maximum Suppression: keep the best box, drop those overlapping it too much.

    Trade-off to discuss: in crowds faces are close, so a too low threshold deletes real
    faces (privacy leak), a too high one keeps duplicates (harmless: blurred twice).
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        order = rest[iou_matrix(boxes[i], boxes[rest])[0] < iou_threshold]
    return keep


def expand_boxes(boxes: np.ndarray, margin: float, img_shape: tuple) -> np.ndarray:
    """Grow each box by `margin` (0.2 = +20% per side length) around its centre, clipped to the image.

    Detectors box the inner face tightly, but hair, ears and chin also identify a person.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if not len(boxes):
        return boxes
    h, w = img_shape[:2]
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    bw, bh = (boxes[:, 2] - boxes[:, 0]) * (1 + margin), (boxes[:, 3] - boxes[:, 1]) * (1 + margin)
    out = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out


class TemporalSmoother:
    """Video: a face missed for a few frames stays anonymised.

    Detectors flicker: a face found in frame t can be missed in frame t+1 (motion blur, a turned
    head) and would be exposed for that frame. Each box is kept for `keep_frames` frames after its
    last detection; a new detection overlapping it (IoU >= match_iou) replaces it.
    Recall over precision: an extra blurred patch for 5 frames costs nothing, one exposed frame leaks.
    """

    def __init__(self, keep_frames: int = 5, match_iou: float = 0.3):
        self.keep_frames = keep_frames
        self.match_iou = match_iou
        self.tracks: list[tuple[np.ndarray, int]] = []  # (box, frames since last seen)

    def update(self, boxes: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        tracks = [(b, 0) for b in boxes]
        for box, age in self.tracks:
            matched = any(iou(box, b) >= self.match_iou for b in boxes)
            if not matched and age + 1 <= self.keep_frames:
                tracks.append((box, age + 1))
        self.tracks = tracks
        return np.array([b for b, _ in tracks], dtype=float).reshape(-1, 4)


def merge_scales(passes: list, img_shape: tuple, max_frac: float, iou_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge the detections of the same image at increasing input sizes.

    The first pass (training size) is kept whole. Later passes see more pixels per face, so they are
    trusted for small faces only: boxes taller than `max_frac` of the longest image side are dropped.
    """
    (boxes, scores), *others = passes
    limit = max_frac * max(img_shape[:2])
    for b, s in others:
        small = b[:, 3] - b[:, 1] < limit
        boxes, scores = np.concatenate([boxes, b[small]]), np.concatenate([scores, s[small]])
    if len(boxes) == 0 or not others:
        return boxes, scores
    keep = nms(boxes, scores, iou_threshold)
    return boxes[keep], scores[keep]
