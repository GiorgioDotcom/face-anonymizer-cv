"""Run one detector on a whole split and store its raw detections (before threshold and margin).

Metrics are computed later by scripts/evaluate.py, so changing a metric does not mean detecting again.

Usage: python scripts/predict.py --detector yolo --weights models/best.pt --split val
       add --raw to skip our preprocessing (ablation study)
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anoncv.data import list_images  # noqa: E402
from anoncv.preprocessing import load_image, preprocess  # noqa: E402
from anoncv.utils import PROJECT_ROOT, get_logger, load_config  # noqa: E402
from run_pipeline import make_detector  # noqa: E402

log = get_logger("predict")
_state = {}


def init(detector: str, weights: str, raw: bool, imgsz: int | None = None) -> None:
    import cv2

    cv2.setNumThreads(1)
    cfg = load_config()
    low = cfg["evaluation"]["low_score"][detector]  # low threshold: AP needs the whole PR curve
    if detector == "hog-svm":
        cfg["classical"]["score_threshold"] = low
    if imgsz:
        cfg["deep"]["scales"] = [imgsz]
    if detector == "yolo":
        cfg["postprocessing"]["conf_threshold"] = low
    _state.update(cfg=cfg, fn=make_detector(detector, weights, cfg), raw=raw)


def run(path: Path):
    img = load_image(path)
    boxes, scores = _state["fn"](img if _state["raw"] else preprocess(img, _state["cfg"]))
    return path.stem, np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(scores, np.float32).ravel(), img.shape[:2]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=["viola-jones", "hog-svm", "yolo"], required=True)
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--imgsz", type=int, default=None, help="YOLO at this single input size (ablation study; default: the sizes in the config, merged)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4, help="processes (YOLO always uses one: it runs on the GPU)")
    args = ap.parse_args()
    root = PROJECT_ROOT / load_config()["paths"]["yolo"]
    paths = list_images(root / "images" / args.split)
    if args.limit:
        paths = paths[:: max(1, len(paths) // args.limit)][: args.limit]
    if args.detector == "yolo":
        init(args.detector, args.weights, args.raw, args.imgsz)
        results = [run(p) for p in paths]
    else:
        with ProcessPoolExecutor(args.workers, initializer=init,
                                 initargs=(args.detector, args.weights, args.raw)) as pool:
            results = list(pool.map(run, paths, chunksize=8))
    out = PROJECT_ROOT / "data" / "processed" / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.split}_{args.detector}{'_raw' if args.raw else ''}{f'_{args.imgsz}' if args.imgsz else ''}{'_sample' if args.limit else ''}.npz"
    np.savez_compressed(out / name, stems=np.array([r[0] for r in results]),
                        shapes=np.array([r[3] for r in results]),
                        counts=np.array([len(r[1]) for r in results]),
                        boxes=np.concatenate([r[1] for r in results]),
                        scores=np.concatenate([r[2] for r in results]))
    log.info("%s: %d images, %d detections", name, len(results), sum(len(r[1]) for r in results))
