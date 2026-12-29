"""Model-agnostic metrics.

Detection: precision/recall at an IoU threshold, AP (area under the PR curve).
Operating point: the score threshold is chosen to reach a target RECALL, because for
anonymisation a missed face (false negative) is a privacy leak while a false positive only
blurs a bit of background.
Anonymisation: how much of each true face is actually hidden, and how many faces leak.
"""

import numpy as np

from .anonymize import anonymization_mask
from .postprocess import iou_matrix


def match_detections(pred: np.ndarray, scores: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5,
                     ignore: np.ndarray | None = None, size_range: tuple[float, float] | None = None):
    """Greedy matching by descending score. Returns (tp flags sorted by score, sorted scores, n_gt).

    `ignore`: boxes that count neither way (WIDER faces flagged invalid): a detection on one of them
    is dropped instead of being called a false positive.
    `size_range` (min, max height in px), COCO style: only faces in the range count as ground truth;
    detections matched to other faces, or unmatched and out of range themselves, are dropped.
    """
    pred, gt = np.asarray(pred, dtype=float).reshape(-1, 4), np.asarray(gt, dtype=float).reshape(-1, 4)
    ignore = np.zeros((0, 4)) if ignore is None else np.asarray(ignore, dtype=float).reshape(-1, 4)
    if size_range is not None:
        h = gt[:, 3] - gt[:, 1]
        inside = (h >= size_range[0]) & (h < size_range[1])
        gt, ignore = gt[inside], np.concatenate([ignore, gt[~inside]])
    order = np.argsort(-np.asarray(scores), kind="stable")
    pred, scores = pred[order], np.asarray(scores)[order]
    overlap = iou_matrix(pred, gt)
    on_ignored = (iou_matrix(pred, ignore) >= iou_thr).any(axis=1) if len(ignore) else np.zeros(len(pred), bool)
    tp, keep = np.zeros(len(pred), dtype=bool), np.ones(len(pred), dtype=bool)
    for k in range(len(pred)):
        j = int(overlap[k].argmax()) if len(gt) else -1
        if j >= 0 and overlap[k, j] >= iou_thr:
            tp[k] = True
            overlap[:, j] = -1.0  # each face can be matched once
        elif on_ignored[k]:
            keep[k] = False
        elif size_range is not None and not size_range[0] <= pred[k, 3] - pred[k, 1] < size_range[1]:
            keep[k] = False
    return tp[keep], scores[keep], len(gt)


def evaluate_dataset(preds: list, gts: list, ignores: list, iou_thr: float = 0.5, size_range=None):
    """Pool the matches of all images, sorted by score: the input of the PR curve and of AP."""
    tps, scs, n = [], [], 0
    for (boxes, scores), gt, ign in zip(preds, gts, ignores):
        tp, sc, k = match_detections(boxes, scores, gt, iou_thr, ign, size_range)
        tps.append(tp)
        scs.append(sc)
        n += k
    tp, sc = np.concatenate(tps), np.concatenate(scs)
    order = np.argsort(-sc, kind="stable")
    return tp[order], sc[order], n


def pr_curve(tp: np.ndarray, n_gt: int) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall after each detection, detections sorted by descending score."""
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    return precision, recall


def average_precision(tp: np.ndarray, n_gt: int) -> float:
    """AP as area under the precision-recall curve (all-point interpolation, as in VOC/COCO)."""
    if n_gt == 0:
        return 0.0
    precision, recall = pr_curve(tp, n_gt)
    r = np.concatenate(([0.0], recall, [1.0]))
    p = np.concatenate(([1.0], precision, [0.0]))
    p = np.maximum.accumulate(p[::-1])[::-1]
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


def threshold_for_recall(tp: np.ndarray, sorted_scores: np.ndarray, n_gt: int, target: float) -> dict:
    """Highest score threshold that still reaches `target` recall, with the precision paid for it.

    If the target is never reached (weak detectors), falls back to the threshold with the best F2
    score, where recall weighs more than precision: the lowest threshold would blur everything.
    """
    precision, recall = pr_curve(tp, n_gt)
    if not len(recall):
        return {"threshold": None, "recall": 0.0, "precision": 0.0, "target_reached": False}
    hits = np.where(recall >= target)[0]
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-9)
    k = int(hits[0]) if len(hits) else int(f2.argmax())
    return {"threshold": float(sorted_scores[k]), "recall": float(recall[k]), "precision": float(precision[k]),
            "target_reached": bool(len(hits))}


def face_coverage(gt_boxes: np.ndarray, hidden_boxes: np.ndarray, img_shape: tuple, shape: str = "ellipse") -> np.ndarray:
    """Fraction of each true face box covered by the anonymisation mask (1.0 = fully hidden)."""
    mask = anonymization_mask(img_shape, hidden_boxes, shape)
    cov = []
    for x1, y1, x2, y2 in np.asarray(gt_boxes).reshape(-1, 4).astype(int):
        area = mask[max(y1, 0):y2, max(x1, 0):x2]
        cov.append(float(area.mean()) if area.size else 0.0)
    return np.array(cov)


def leak_rate(coverages: np.ndarray, min_coverage: float = 0.5) -> float:
    """Share of true faces hidden less than `min_coverage`: the privacy metric of the project."""
    coverages = np.asarray(coverages)
    return float((coverages < min_coverage).mean()) if coverages.size else 0.0
