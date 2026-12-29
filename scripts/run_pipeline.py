"""Anonymise an image, a video or the webcam.

Usage:
    python scripts/run_pipeline.py photo.jpg --detector viola-jones --out photo_anon.jpg
    python scripts/run_pipeline.py clip.mp4 --detector yolo --weights models/best.pt --out clip_anon.mp4
    python scripts/run_pipeline.py 0 --detector yolo --weights models/best.pt      # webcam, q to quit

Detectors: viola-jones (works out of the box), hog-svm (needs scripts/train_classical.py),
yolo (needs fine-tuned weights).
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anoncv import pipeline  # noqa: E402
from anoncv.preprocessing import load_image  # noqa: E402
from anoncv.utils import PROJECT_ROOT, load_config, set_seed  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def make_detector(name: str, weights: str, cfg: dict):
    if name == "viola-jones":
        from anoncv.detection.classical import viola_jones

        return viola_jones(cfg)
    if name == "hog-svm":
        import joblib

        from anoncv.detection import classical

        clf = joblib.load(PROJECT_ROOT / cfg["paths"]["models"] / "hog_svm.joblib")
        return lambda img: classical.detect(img, clf, cfg)
    from anoncv.detection import deep

    return deep.detector(deep.load(weights), cfg)


def frames(cap: cv2.VideoCapture):
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="image, video file, or webcam index (e.g. 0)")
    ap.add_argument("--detector", choices=["viola-jones", "hog-svm", "yolo"], default="viola-jones")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--min-score", type=float, default=None, help="operating point chosen on validation")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = pipeline.configure(load_config(), args.detector)
    set_seed(cfg["seed"])
    det = make_detector(args.detector, args.weights, cfg)

    if Path(args.source).suffix.lower() not in VIDEO_EXT and not args.source.isdigit():
        res = pipeline.anonymize_image(load_image(args.source), det, cfg, args.min_score)
        out = args.out or str(Path(args.source).with_name(Path(args.source).stem + "_anon.jpg"))
        cv2.imwrite(out, res["image"])
        print(f"{len(res['boxes'])} faces hidden -> {out}")
        raise SystemExit

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    writer = None
    for frame in pipeline.anonymize_video(frames(cap), det, cfg, args.min_score):
        if args.out:
            if writer is None:
                h, w = frame.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        else:
            cv2.imshow("anonymised (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
