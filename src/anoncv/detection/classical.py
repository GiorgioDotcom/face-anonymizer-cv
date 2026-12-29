"""Classical face detectors.

1. HOG + linear SVM, trained by us on WIDER FACE crops, run as a sliding window over an image
   pyramid. Same recipe as the pedestrian lab of the course (repo-docente/module-3/lab-m03-11-4-inria.py)
   with a square window. Training: face crops (positives) vs random background patches (negatives),
   then one round of hard negative mining (the false positives of the first model become negatives).
2. Viola-Jones: OpenCV's pre-trained Haar cascade, used only as a reference point (Haar features +
   AdaBoost + attentional cascade, Guida Completa). Not trained by us: it shows where a 2001
   detector stands against ours and against YOLO.
"""

import cv2
import numpy as np
from sklearn.svm import LinearSVC

from ..features import extract_hog, hog_descriptor, to_gray
from ..postprocess import iou, nms


def square_crop(img: np.ndarray, box, size: tuple[int, int]) -> np.ndarray | None:
    """Square crop centred on a face box (side = longest box side), resized to the HOG window."""
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(round(cx - side / 2)), int(round(cy - side / 2))
    c, d = a + int(round(side)), b + int(round(side))
    h, w = img.shape[:2]
    if a < 0 or b < 0 or c > w or d > h or side < 2:
        return None  # face cut by the image border: skip rather than train on padding
    return cv2.resize(img[b:d, a:c], size)


def positive_patches(img: np.ndarray, boxes: np.ndarray, cfg: dict) -> list[np.ndarray]:
    """Face crops large enough to carry a HOG pattern (smaller faces are left to YOLO)."""
    win = tuple(cfg["classical"]["hog"]["win_size"])
    min_px = cfg["data"]["min_face_px"]
    out = []
    for box in boxes:
        if min(box[2] - box[0], box[3] - box[1]) >= min_px:
            crop = square_crop(img, box, win)
            if crop is not None:
                out.append(crop)
    return out


def negative_patches(img: np.ndarray, boxes: np.ndarray, cfg: dict, rng: np.random.Generator) -> list[np.ndarray]:
    """Random square background patches at random scales, overlapping no face more than `neg_max_iou`."""
    c = cfg["classical"]
    win = tuple(c["hog"]["win_size"])
    h, w = img.shape[:2]
    out, tries = [], 0
    while len(out) < c["neg_per_image"] and tries < 20 * c["neg_per_image"]:
        tries += 1
        side = int(rng.integers(win[0], max(win[0] + 1, min(h, w) // 2 + 1)))
        if side > min(h, w):
            break
        x, y = int(rng.integers(0, w - side + 1)), int(rng.integers(0, h - side + 1))
        cand = np.array([x, y, x + side, y + side], dtype=float)
        if all(iou(cand, b) < c["neg_max_iou"] for b in boxes):
            out.append(cv2.resize(img[y:y + side, x:x + side], win))
    return out


def describe(patches: list[np.ndarray], cfg: dict) -> np.ndarray:
    """HOG vectors of a list of patches: (N, D) float32. Kept instead of the pixels to save memory."""
    hog = hog_descriptor(cfg)
    feats = [extract_hog(p, hog) for p in patches]
    return np.array(feats, dtype=np.float32).reshape(-1, hog.getDescriptorSize())


def train(pos: np.ndarray, neg: np.ndarray, cfg: dict) -> LinearSVC:
    """Fit a linear SVM on HOG vectors: face crops (1) vs background crops (0)."""
    X = np.concatenate([pos, neg])
    y = np.array([1] * len(pos) + [0] * len(neg))
    return LinearSVC(C=cfg["classical"]["svm_c"]).fit(X, y)


def hard_negatives(img: np.ndarray, gt: np.ndarray, clf: LinearSVC, cfg: dict) -> list[np.ndarray]:
    """False positives of a trained model (no overlap with any true face) as new negative patches.

    At most `max_hard_per_image`, the highest-scoring first (boxes come sorted from NMS): the most
    confident mistakes teach the most, and the cap keeps one busy image from dominating the set.
    """
    c = cfg["classical"]
    win = tuple(c["hog"]["win_size"])
    out = []
    boxes, _ = detect(img, clf, cfg)
    for b in boxes:
        if len(out) >= c["max_hard_per_image"]:
            break
        if all(iou(b, g) < c["neg_max_iou"] for g in gt):
            x1, y1, x2, y2 = (int(v) for v in b)
            if x2 > x1 and y2 > y1:
                out.append(cv2.resize(img[y1:y2, x1:x2], win))
    return out


def detect(img: np.ndarray, clf: LinearSVC, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Slide the window over an image pyramid, score with the SVM, keep positives, apply NMS.

    Small faces are found at the original scale, large faces once the image has been shrunk
    enough that they fit the 64x64 window.
    """
    c = cfg["classical"]
    hog = hog_descriptor(cfg)
    win_w, win_h = c["hog"]["win_size"]
    stride = c["window_stride"]
    gray = to_gray(img)
    boxes, scores = [], []
    scale = 1.0 / c["upscale"]  # start enlarged: a 32 px face must grow to fill the 64 px window
    current = cv2.resize(gray, None, fx=c["upscale"], fy=c["upscale"]) if c["upscale"] != 1 else gray
    while current.shape[0] >= win_h and current.shape[1] >= win_w:
        # hog.compute with a stride returns every window in one call (row by row), sharing the
        # cell histograms between overlapping windows: far faster than cropping each window.
        nx = (current.shape[1] - win_w) // stride + 1
        feats = hog.compute(current, winStride=(stride, stride)).reshape(-1, hog.getDescriptorSize())
        s = clf.decision_function(feats)
        idx = np.where(s > c["score_threshold"])[0]
        x, y = (idx % nx) * stride, (idx // nx) * stride
        boxes.append(np.stack([x, y, x + win_w, y + win_h], axis=1) * scale)
        scores.append(s[idx])
        scale *= c["pyramid_scale"]
        current = cv2.resize(gray, (int(gray.shape[1] / scale), int(gray.shape[0] / scale)))
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    keep = nms(boxes, scores, cfg["postprocessing"]["nms_iou"])
    return boxes[keep], scores[keep]


def viola_jones(cfg: dict):
    """Return a detector function backed by OpenCV's frontal-face Haar cascade.

    Scores are the cascade's level weights (confidence of the last stage), needed to draw a PR curve.
    """
    v = cfg["classical"]["viola_jones"]
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def fn(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rects, _, weights = cascade.detectMultiScale3(
            to_gray(img), scaleFactor=v["scale_factor"], minNeighbors=v["min_neighbors"],
            minSize=tuple(v["min_size"]), outputRejectLevels=True)
        if len(rects) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        rects = np.asarray(rects, dtype=float)
        boxes = np.stack([rects[:, 0], rects[:, 1], rects[:, 0] + rects[:, 2], rects[:, 1] + rects[:, 3]], axis=1)
        return boxes, np.asarray(weights, dtype=float).ravel()

    return fn
