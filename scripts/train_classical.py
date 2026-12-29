"""Train the HOG + linear SVM face detector on a subset of our WIDER train split.

    1. positives: square face crops (faces >= min_face_px), negatives: random background patches
    2. fit the linear SVM
    3. hard negative mining: run the detector on training images, add its false positives
       as negatives, refit (`hard_negative_rounds` times)

Needs scripts/prepare_wider.py first. Output: models/hog_svm.joblib

Usage: python scripts/train_classical.py --max-images 1500
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anoncv.data import list_images, read_yolo_labels  # noqa: E402
from anoncv.detection import classical  # noqa: E402
from anoncv.preprocessing import load_image, preprocess  # noqa: E402
from anoncv.utils import PROJECT_ROOT, get_logger, load_config, set_seed  # noqa: E402

log = get_logger("train_classical")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=1500)
    ap.add_argument("--mining-images", type=int, default=200, help="images scanned for hard negatives")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    yolo = PROJECT_ROOT / cfg["paths"]["yolo"]
    paths = list_images(yolo / "images" / "train")
    rng.shuffle(paths)
    paths = paths[: args.max_images]

    def load(p: Path):
        img = preprocess(load_image(p), cfg)
        return img, read_yolo_labels(yolo / "labels" / "train" / f"{p.stem}.txt", img.shape[1], img.shape[0])

    # one image in memory at a time: only its HOG vectors are kept
    pos, neg = [], []
    for p in paths:
        img, gt = load(p)
        pos.append(classical.describe(classical.positive_patches(img, gt, cfg), cfg))
        neg.append(classical.describe(classical.negative_patches(img, gt, cfg, rng), cfg))
    pos, neg = np.concatenate(pos), np.concatenate(neg)
    log.info("patches: %d positive, %d negative", len(pos), len(neg))
    clf = classical.train(pos, neg, cfg)

    for r in range(cfg["classical"]["hard_negative_rounds"]):
        hard = np.concatenate([classical.describe(classical.hard_negatives(*load(p), clf, cfg), cfg)
                               for p in paths[: args.mining_images]])
        log.info("round %d: %d hard negatives", r + 1, len(hard))
        neg = np.concatenate([neg, hard])
        clf = classical.train(pos, neg, cfg)

    out = PROJECT_ROOT / cfg["paths"]["models"] / "hog_svm.joblib"
    joblib.dump(clf, out)
    log.info("saved %s", out)
