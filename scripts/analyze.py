"""Material for the report that needs the images: anonymisation methods, speed, qualitative figures.

    methods    how much of a face survives each method: SSIM with the original and share of hidden faces
               that YOLO still recognises as a face
    speed      seconds per image of each detector, one image at a time
    figures    detector comparison and failure cases
    overview   face sizes and training curve

Usage: python scripts/analyze.py methods | speed | figures | overview
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anoncv.anonymize import anonymize  # noqa: E402
from anoncv.pipeline import configure  # noqa: E402
from anoncv.postprocess import expand_boxes, iou_matrix  # noqa: E402
from anoncv.preprocessing import load_image, preprocess  # noqa: E402
from anoncv.utils import PROJECT_ROOT, get_logger, load_config  # noqa: E402
from evaluate import NAMES, ground_truth, load_predictions, prediction_file  # noqa: E402
from run_pipeline import make_detector  # noqa: E402

log = get_logger("analyze")
DOCS = PROJECT_ROOT / "docs"


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity of two gray images (Wang et al. 2004), Gaussian window 11, sigma 1.5."""
    a, b = a.astype(float), b.astype(float)

    def g(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    ma, mb = g(a), g(b)
    va, vb, cab = g(a * a) - ma**2, g(b * b) - mb**2, g(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean())


def image_path(cfg: dict, stem: str) -> Path:
    return next((PROJECT_ROOT / cfg["paths"]["yolo"] / "images" / "test").glob(f"{stem}.*"))


def methods(cfg: dict, weights: str, n_images: int = 150) -> None:
    """True boxes are used, so this measures the anonymisation alone, not the detector."""
    gt, det = ground_truth(cfg), make_detector("yolo", weights, configure(cfg, "yolo"))
    thr = json.loads((DOCS / "results" / "test_metrics.json").read_text())["yolo"]["threshold"]
    stems = [s for s in sorted(load_predictions(prediction_file("test", "yolo", cfg))) if len(gt[s][0]) and np.ptp(gt[s][0][:, 1::2], axis=1).max() >= 80]
    stems = [stems[i] for i in np.linspace(0, len(stems) - 1, n_images).astype(int)]
    out = {}
    variants = {"none": None, "gaussian": {}, "gaussian (weak, 0.15)": {"method": "gaussian", "blur_kernel_frac": 0.15},
                "pixelate": {"method": "pixelate"}, "fill": {"method": "fill"}}
    for name, change in variants.items():
        c, sims, seen = copy.deepcopy(cfg), [], []
        c["anonymization"].update(change or {})
        for s in stems:
            img = load_image(image_path(cfg, s))
            faces = gt[s][0]
            faces = faces[(faces[:, 3] - faces[:, 1]) >= 80]  # large faces: the ones a blur may leave readable
            hid = img if change is None else anonymize(img, expand_boxes(gt[s][0], cfg["postprocessing"]["box_margin"], img.shape), c)
            boxes, scores = det(hid)
            boxes = boxes[scores >= thr]
            seen += list((iou_matrix(faces, boxes) >= 0.5).any(axis=1)) if len(boxes) else [False] * len(faces)
            for x1, y1, x2, y2 in faces.astype(int):
                a, b = (cv2.cvtColor(i[max(y1, 0):y2, max(x1, 0):x2], cv2.COLOR_BGR2GRAY) for i in (img, hid))
                sims.append(ssim(cv2.resize(a, (96, 96)), cv2.resize(b, (96, 96))))
        out[name] = {"faces": len(sims), "ssim": float(np.mean(sims)), "still_detected": float(np.mean(seen))}
        log.info("%s %s", name, out[name])
    (DOCS / "results" / "methods.json").write_text(json.dumps(out, indent=1))


def overview(cfg: dict) -> None:
    """Face heights in the validation and test sets, and the validation AP while YOLO was training."""
    gt = ground_truth(cfg)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    bins = np.geomspace(3, 1000, 40)
    for split, det in (("val", "yolo"), ("test", "yolo")):
        faces = np.concatenate([gt[s][0] for s in load_predictions(prediction_file(split, det, cfg))])
        h = faces[:, 3] - faces[:, 1]
        log.info("%s: %d faces, median height %.0f px, %.0f%% under 20 px, %.0f%% under 50 px", split, len(h), np.median(h),
                 100 * (h < 20).mean(), 100 * (h < 50).mean())
        ax[0].hist(h, bins, weights=np.full(len(h), 100 / len(h)), histtype="step", linewidth=1.8, label=split)
    ax[0].axvline(20, color="gray", linestyle="--", linewidth=1)
    ax[0].set(xscale="log", xlabel="face height (px, log scale)", ylabel="% of faces", title="Face size")
    ap, frozen = [], 0
    for part in ("phase1", "phase2"):
        d = np.genfromtxt(DOCS / "results" / "training" / f"{part}.csv", delimiter=",", names=True, deletechars="")
        ap += list(d["metrics/mAP50(B)"])
        frozen = frozen or len(ap)
    ax[1].plot(range(1, len(ap) + 1), ap, marker="o", markersize=3, label="AP@0.5 on validation (640 px)")
    ax[1].axvline(frozen + 0.5, color="gray", linestyle="--", linewidth=1, label="backbone unfrozen")
    ax[1].set(xlabel="epoch", title="YOLOv8n fine-tuning")
    for x in ax:
        x.grid(alpha=0.3)
        x.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "figures" / "overview.png", dpi=150)


def speed(cfg: dict, weights: str, n_images: int = 60) -> None:
    stems = sorted(load_predictions(prediction_file("test", "yolo", cfg)))
    imgs = [load_image(image_path(cfg, stems[i])) for i in np.linspace(0, len(stems) - 1, n_images).astype(int)]
    out = {}
    t = time.perf_counter()
    for im in imgs:
        preprocess(im, cfg)
    out["preprocessing"] = (time.perf_counter() - t) / n_images
    for name in NAMES:
        fn = make_detector(name, weights, configure(cfg, name))
        for im in imgs[:5]:
            fn(im)  # warm-up
        t = time.perf_counter()
        for im in imgs:
            fn(im)
        out[name] = (time.perf_counter() - t) / n_images
    log.info(out)
    (DOCS / "results" / "speed.json").write_text(json.dumps(out, indent=1))


def draw(img, boxes, colour, thick=2):
    for b in np.asarray(boxes).astype(int):
        cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), colour, thick)
    return img


def show(ax, img, title):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def figures(cfg: dict, stems_compare: list[str], stems_fail: list[str]) -> None:
    gt, met = ground_truth(cfg), json.loads((DOCS / "results" / "test_metrics.json").read_text())
    preds = {d: load_predictions(prediction_file("test", d, cfg)) for d in NAMES}

    def private(s):
        """The report is public: every face is blurred in the figures before the boxes are drawn."""
        img = load_image(image_path(cfg, s))
        return img, anonymize(img, np.concatenate([gt[s][0], gt[s][2], kept("yolo", s)]), cfg)

    def kept(d, s):
        boxes, scores, _ = preds[d][s]
        return boxes[scores >= met[d]["threshold"]]

    fig, axes = plt.subplots(len(stems_compare), 4, figsize=(12, 2.4 * len(stems_compare)), squeeze=False)
    for row, s in zip(axes, stems_compare):
        img, blurred = private(s)
        for ax, d in zip(row, NAMES):
            show(ax, draw(blurred.copy(), kept(d, s), (0, 220, 0), 3), NAMES[d])
        hidden = expand_boxes(kept("yolo", s), cfg["postprocessing"]["box_margin"], img.shape)
        show(row[3], anonymize(img, hidden, cfg), "output (YOLO + Gaussian)")
    fig.tight_layout()
    fig.savefig(DOCS / "figures" / "comparison.jpg", dpi=150)

    cols = 3
    rows = -(-len(stems_fail) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, s in zip(axes.ravel(), stems_fail):
        img, faces, k = private(s)[1], gt[s][0], kept("yolo", s)
        m = iou_matrix(faces, k) >= 0.5
        draw(img, faces[~m.any(axis=1)], (0, 0, 255), 3)
        draw(img, k[~(iou_matrix(k, np.concatenate([faces, gt[s][2]])) >= 0.5).any(axis=1)], (0, 200, 255), 3)
        draw(img, faces[m.any(axis=1)], (0, 220, 0), 2)
        show(ax, img, s.split("_", 1)[1][:45])
    fig.tight_layout()
    fig.savefig(DOCS / "figures" / "failures.jpg", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["methods", "speed", "figures", "overview"])
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--fail", nargs="*", default=[])
    args = ap.parse_args()
    conf = load_config()
    if args.what == "figures":
        figures(conf, args.compare, args.fail)
    elif args.what == "overview":
        overview(conf)
    else:
        {"methods": methods, "speed": speed}[args.what](conf, args.weights)
