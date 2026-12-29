"""Metrics, tables and plots from the stored detections (scripts/predict.py).

    1. operating point of each detector, chosen on VALIDATION only
    2. on the requested split: AP@0.5, AP@0.5:0.95, AP by face height, precision and recall at the
       operating point, leak rate (with and without the box margin), recall by WIDER attribute

Output: docs/results/{split}_metrics.json, docs/figures/{split}_*.png

Usage: python scripts/evaluate.py --split test
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anoncv import evaluate as ev  # noqa: E402
from anoncv.data import read_wider_annotations  # noqa: E402
from anoncv.postprocess import expand_boxes, iou_matrix  # noqa: E402
from anoncv.utils import PROJECT_ROOT, get_logger, load_config  # noqa: E402

log = get_logger("evaluate")
NAMES = {"viola-jones": "Viola-Jones (reference)", "hog-svm": "HOG + SVM", "yolo": "YOLOv8n fine-tuned"}
INVALID = 3  # column of the `invalid` flag in the annotation attributes


def ground_truth(cfg: dict) -> dict:
    """image stem -> (valid boxes, their attributes, invalid boxes), for every annotated image."""
    folder, out = PROJECT_ROOT / cfg["paths"]["wider"] / "wider_face_split", {}
    for part in ("train", "val"):
        for rel, a in read_wider_annotations(folder / f"wider_face_{part}_bbx_gt.txt", drop_invalid=False).items():
            bad = a["attrs"][:, INVALID] == 1
            out[Path(rel).stem] = (a["boxes"][~bad], a["attrs"][~bad], a["boxes"][bad])
    return out


def load_predictions(name: str) -> dict | None:
    path = PROJECT_ROOT / "data" / "processed" / "predictions" / f"{name}.npz"
    if not path.exists():
        return None
    z = np.load(path)
    cut = np.cumsum(z["counts"])[:-1]
    return dict(zip(z["stems"].tolist(), zip(np.split(z["boxes"], cut), np.split(z["scores"], cut), z["shapes"].tolist())))


def prediction_file(split: str, det: str, cfg: dict) -> str:
    """The predictions made the way the final pipeline runs this detector (with or without preprocessing)."""
    return f"{split}_{det}" + ("" if det in cfg["preprocessing"]["use_for"] else "_raw")


def aligned(preds: dict, gt: dict):
    stems = sorted(preds)
    return [preds[s][:2] for s in stems], [gt[s][0] for s in stems], [gt[s][1] for s in stems], [gt[s][2] for s in stems]


def background_hidden(preds: dict, gt: dict, thr: float, cfg: dict) -> float:
    """Mean share of each image's background that would be hidden for nothing at this threshold.

    Leak rate alone would reward blurring everything, so the two are always read together.
    """
    margin, shape_kind = cfg["postprocessing"]["box_margin"], cfg["anonymization"]["shape"]
    out = []
    for stem, (boxes, scores, shape) in preds.items():
        shape = tuple(shape)
        faces = np.concatenate([gt[stem][0], gt[stem][2]])
        background = ~ev.anonymization_mask(shape, expand_boxes(faces, 2 * margin, shape), "rect")
        hidden = ev.anonymization_mask(shape, expand_boxes(boxes[scores >= thr], margin, shape), shape_kind)
        out.append((hidden & background).sum() / max(background.sum(), 1))
    return float(np.mean(out))


def operating_point(preds: dict, gt: dict, cfg: dict) -> dict:
    """Lowest threshold that hides at most `max_background_hidden` of the background on validation.

    Hiding more never uncovers a face, so within the accepted cost the lowest threshold is the safest.
    The same budget for every detector also makes their leak rates comparable. Bisection works because
    the hidden background can only shrink as the threshold grows. The precision at the target recall
    (faces at least `operating_min_px` tall) is reported next to it.
    """
    e = cfg["evaluation"]
    p, g, _, ign = aligned(preds, gt)
    tp, sc, n = ev.evaluate_dataset(p, g, ign, e["iou_threshold"], (e["operating_min_px"], 1e9))
    at_recall = ev.threshold_for_recall(tp, sc, n, e["target_recall"])
    scores = np.unique(np.concatenate([s for _, s in p]))
    lo, hi = 0, len(scores) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if background_hidden(preds, gt, float(scores[mid]), cfg) <= e["max_background_hidden"]:
            hi = mid
        else:
            lo = mid + 1
    thr = float(scores[lo])
    return {"threshold": thr, "background_hidden": background_hidden(preds, gt, thr, cfg), "at_target_recall": at_recall}


def metrics(preds: dict, gt: dict, thr: float, cfg: dict) -> tuple[dict, tuple]:
    e = cfg["evaluation"]
    p, g, attrs, ign = aligned(preds, gt)
    out = {"images": len(p), "faces": int(sum(len(x) for x in g)), "threshold": thr}
    tp, sc, n = ev.evaluate_dataset(p, g, ign)
    out["AP50"] = ev.average_precision(tp, n)
    out["AP50_95"] = float(np.mean([ev.average_precision(*ev.evaluate_dataset(p, g, ign, t)[::2])
                                    for t in np.arange(0.5, 1.0, 0.05)]))
    out["by_size"] = {}
    for name, rng in e["size_groups"].items():
        t, s, k = ev.evaluate_dataset(p, g, ign, 0.5, rng)
        out["by_size"][name] = {"faces": k, "AP50": ev.average_precision(t, k), "recall": float(t[s >= thr].sum() / max(k, 1))}
    hit = sc >= thr
    out["precision"], out["recall"] = float(tp[hit].mean()) if hit.any() else 0.0, float(tp[hit].sum() / n)

    # privacy: is each true face actually hidden at the operating point?
    big = e["operating_min_px"]
    margin, shape_kind = cfg["postprocessing"]["box_margin"], cfg["anonymization"]["shape"]
    cov, cov0, heights, found = [], [], [], []
    for (boxes, scores), faces, stem in zip(p, g, sorted(preds)):
        shape = tuple(preds[stem][2])
        kept = boxes[scores >= thr]
        hidden = expand_boxes(kept, margin, shape)
        if not len(faces):
            continue
        cov.append(ev.face_coverage(faces, hidden, shape, shape_kind))
        cov0.append(ev.face_coverage(faces, kept, shape, shape_kind))
        heights.append(faces[:, 3] - faces[:, 1])
        found.append((iou_matrix(faces, kept) >= 0.5).any(axis=1) if len(kept) else np.zeros(len(faces), bool))
    cov, cov0, heights, found = map(np.concatenate, (cov, cov0, heights, found))
    tall = heights >= big
    out["leak_rate"] = ev.leak_rate(cov, e["leak_coverage"])
    out["background_hidden"] = background_hidden(preds, gt, thr, cfg)
    out["leak_rate_no_margin"] = ev.leak_rate(cov0, e["leak_coverage"])
    out[f"leak_rate_faces_over_{big}px"] = ev.leak_rate(cov[tall], e["leak_coverage"])

    a = np.concatenate([x for x in attrs if len(x)])
    groups = {"blur": (0, ["none", "normal", "heavy"]), "occlusion": (4, ["none", "partial", "heavy"]),
              "pose": (5, ["typical", "atypical"]), "illumination": (2, ["normal", "extreme"])}
    # only faces above the size limit, otherwise every attribute would just measure face size again
    out["recall_by_attribute"] = {
        g_: {lab: {"faces": int((m := tall & (a[:, col] == i)).sum()), "recall": float(found[m].mean()) if m.any() else None}
             for i, lab in enumerate(labels)} for g_, (col, labels) in groups.items()}
    return out, (tp, n, heights, found)


def plots(curves: dict, split: str, out: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.array([5, 10, 15, 20, 30, 50, 80, 120, 200, 300, 1000])
    for name, (tp, n, heights, found) in curves.items():
        p, r = ev.pr_curve(tp, n)
        ax[0].plot(r, p, label=NAMES[name])
        k = np.digitize(heights, bins) - 1
        ax[1].plot([f"{a}-{b}" for a, b in zip(bins, bins[1:])],
                   [found[k == i].mean() if (k == i).any() else np.nan for i in range(len(bins) - 1)], marker="o", label=NAMES[name])
    ax[0].set(xlabel="recall", ylabel="precision", title="Precision-recall, IoU 0.5", xlim=(0, 1), ylim=(0, 1.02))
    ax[1].set(xlabel="face height (px)", ylabel="recall at the operating point", title="Recall by face size", ylim=(0, 1.02))
    ax[1].tick_params(axis="x", rotation=45)
    for x in ax:
        x.grid(alpha=0.3)
        x.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{split}_curves.png", dpi=170)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--suffix", default=None, help="force one set of predictions: '' preprocessed, _raw, _sample (default: as in the final pipeline)")
    args = ap.parse_args()
    cfg = load_config()
    gt = ground_truth(cfg)
    results, curves = {}, {}
    for det in NAMES:
        name = prediction_file("{}", det, cfg) if args.suffix is None else "{}_" + det + args.suffix
        val, pred = load_predictions(name.format("val")), load_predictions(name.format(args.split))
        if val is None or pred is None:
            log.warning("%s: no predictions, skipped", det)
            continue
        op = operating_point(val, gt, cfg)
        results[det], curves[det] = metrics(pred, gt, op["threshold"], cfg)
        results[det]["operating_point_on_val"] = op
        r = results[det]
        log.info("%-12s AP50 %.3f  AP50:95 %.3f  P %.3f  R %.3f  leak %.3f  bg hidden %.3f", det, r["AP50"], r["AP50_95"], r["precision"], r["recall"], r["leak_rate"],
                 r["background_hidden"])
    tag = "" if args.suffix is None else (args.suffix or "_preprocessed")
    docs = PROJECT_ROOT / "docs"
    (docs / "results").mkdir(exist_ok=True)
    (docs / "figures").mkdir(exist_ok=True)
    (docs / "results" / f"{args.split}_metrics{tag}.json").write_text(json.dumps(results, indent=1))
    plots(curves, args.split + tag, docs / "figures")
