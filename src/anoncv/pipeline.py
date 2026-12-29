"""End-to-end anonymisation.

    image -> preprocess (denoise, CLAHE) -> detect faces (any detector) -> [operating-point threshold]
          -> enlarge boxes -> [video: temporal smoothing] -> blur / pixelate / fill -> output

Detection runs on the preprocessed image (for the detectors that benefit from it), the anonymisation is applied to the ORIGINAL image:
preprocessing only helps the detector and must not alter what the user gets back.
"""

import copy
from collections.abc import Callable, Iterable, Iterator

import numpy as np

from .anonymize import anonymize
from .postprocess import TemporalSmoother, expand_boxes
from .preprocessing import preprocess

Detector = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def configure(cfg: dict, detector: str) -> dict:
    """Copy of the configuration with the choices made on validation for this detector:
    whether to preprocess, and the score threshold of its operating point (null = its own default)."""
    out = copy.deepcopy(cfg)
    out["preprocessing"]["enabled"] = detector in cfg["preprocessing"]["use_for"]
    thr = cfg["postprocessing"]["operating_point"][detector]
    if thr is not None:
        if detector == "yolo":
            out["postprocessing"]["conf_threshold"] = thr
        if detector == "hog-svm":
            out["classical"]["score_threshold"] = thr
    out["postprocessing"]["min_score"] = thr
    return out


def detect_faces(img: np.ndarray, detector_fn: Detector, cfg: dict,
                 min_score: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Faces to hide, enlarged by the margin.

    Each detector already applies its own default threshold (SVM decision > 0, cascade
    min_neighbors, YOLO conf). `min_score` (or the one set by `configure`) overrides it with the operating point chosen on the
    validation set by `evaluate.threshold_for_recall`; scores are on each detector's own scale.
    """
    p = cfg["postprocessing"]
    min_score = p.get("min_score") if min_score is None else min_score
    boxes, scores = detector_fn(preprocess(img, cfg) if cfg["preprocessing"].get("enabled", True) else img)
    boxes, scores = np.asarray(boxes, dtype=float).reshape(-1, 4), np.asarray(scores, dtype=float)
    if min_score is not None:
        keep = scores >= min_score
        boxes, scores = boxes[keep], scores[keep]
    return expand_boxes(boxes, cfg["postprocessing"]["box_margin"], img.shape), scores


def anonymize_image(img: np.ndarray, detector_fn: Detector, cfg: dict, min_score: float | None = None) -> dict:
    boxes, scores = detect_faces(img, detector_fn, cfg, min_score)
    return {"image": anonymize(img, boxes, cfg), "boxes": boxes, "scores": scores}


def anonymize_video(frames: Iterable[np.ndarray], detector_fn: Detector, cfg: dict,
                    min_score: float | None = None) -> Iterator[np.ndarray]:
    """Frame by frame, with temporal smoothing so a face missed for a few frames stays hidden."""
    t = cfg["postprocessing"]["temporal"]
    smoother = TemporalSmoother(t["keep_frames"], t["match_iou"])
    for frame in frames:
        boxes, _ = detect_faces(frame, detector_fn, cfg, min_score)
        yield anonymize(frame, smoother.update(boxes), cfg)
