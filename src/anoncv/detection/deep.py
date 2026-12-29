"""Deep face detector: YOLOv8 fine-tuned on WIDER FACE (transfer learning).

Why start from COCO weights: the backbone already knows edges, textures and people, so it adapts
with far less data and compute than training from scratch. COCO has no "face" class, so the
single-class face head is genuinely trained by us. Custom logic required by the exam: two-phase
fine-tuning (frozen backbone, then unfrozen), recall-driven confidence threshold, box margin,
temporal smoothing and the anonymisation itself on top.

Training runs locally on the Apple GPU (MPS) with scripts/train_yolo.py, or on CUDA if available.
"""

from pathlib import Path

import numpy as np

from ..postprocess import merge_scales


def write_dataset_yaml(yolo_root: str | Path, out_path: str | Path) -> Path:
    """Ultralytics dataset file for the converted WIDER FACE (see scripts/prepare_wider.py)."""
    root = Path(yolo_root).resolve()
    text = (f"path: {root}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            "names:\n  0: face\n")
    out = Path(out_path)
    out.write_text(text)
    return out


def load(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)


def best_device() -> str:
    import torch

    return "0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def finetune(data_yaml: str, cfg: dict, project: str = "runs/detect", fraction: float = 1.0) -> Path:
    """Two-phase fine-tuning; returns the path of the best weights (chosen on our validation split).

    Phase 1: backbone frozen, only neck and head learn. The new head starts random and its large
             first gradients would damage the pre-trained backbone.
    Phase 2: everything unfrozen at a lower learning rate, so the backbone adapts to small faces.
    The optimizer is explicit because Ultralytics' default ("auto") silently ignores lr0.
    """
    d, a = cfg["deep"], cfg["preprocessing"]["augmentation"]
    common = dict(data=str(data_yaml), batch=d["batch"], imgsz=cfg["preprocessing"]["image_size"],
                  optimizer=d["optimizer"], seed=cfg["seed"], project=str(Path(project).resolve()), exist_ok=True,
                  device=best_device(), workers=d["workers"], fraction=fraction, hsv_v=a["brightness"],
                  degrees=a["rotation_deg"], max_det=cfg["postprocessing"]["max_det"], fliplr=a["hflip"], flipud=a["vflip"])
    # an interrupted phase 2 restarts from its last finished epoch
    interrupted = Path(project).resolve() / "phase2" / "weights" / "last.pt"
    if interrupted.exists():
        m2 = load(str(interrupted))
        m2.train(resume=True)
        return Path(m2.trainer.best)
    m1 = load(d["detector"])
    m1.train(epochs=d["epochs_frozen"], lr0=d["lr0"], freeze=d["freeze_layers"], name="phase1", **common)
    m2 = load(str(m1.trainer.last))
    m2.train(epochs=d["epochs_full"], lr0=d["lr0_full"], close_mosaic=d["close_mosaic"], name="phase2", **common)
    return Path(m2.trainer.best)


def detector(model, cfg: dict):
    """Detector function with the common contract: one YOLO pass per input size, then merged.

    NMS runs inside YOLO with our IoU threshold, and once more on the merged boxes."""
    p = cfg["postprocessing"]

    def fn(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        passes = []
        for size in cfg["deep"]["scales"]:
            res = model.predict(img_bgr, conf=p["conf_threshold"], iou=p["nms_iou"],
                                max_det=p["max_det"], imgsz=size, verbose=False)[0]
            passes.append((res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()))
        return merge_scales(passes, img_bgr.shape, cfg["deep"]["fine_max_frac"], p["nms_iou"])

    return fn
