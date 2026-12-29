"""Convert WIDER FACE to YOLO format with our split.

    WIDER_train  -> train / val, split by event folder (no event in both)
    WIDER_val    -> test (untouched until the final evaluation)

Expected input (download from the official WIDER FACE page, check the licence):
    data/raw/wider_face/WIDER_train/images/<event>/<img>.jpg
    data/raw/wider_face/WIDER_val/images/<event>/<img>.jpg
    data/raw/wider_face/wider_face_split/wider_face_{train,val}_bbx_gt.txt

Output: data/processed/yolo/{images,labels}/{train,val,test}/ + data/processed/yolo/wider.yaml
Images are symlinked, not copied.

Usage: python scripts/prepare_wider.py
"""

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anoncv.data import event_from_path, read_wider_annotations, split_by_group, to_yolo_lines  # noqa: E402
from anoncv.detection.deep import write_dataset_yaml  # noqa: E402
from anoncv.utils import PROJECT_ROOT, get_logger, load_config  # noqa: E402

log = get_logger("prepare_wider")


def export(items: list[str], ann: dict, img_dir: Path, out: Path, split: str) -> None:
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for rel in items:
        src = img_dir / rel
        img = cv2.imread(str(src))
        if img is None:
            log.warning("unreadable, skipped: %s", src)
            continue
        h, w = img.shape[:2]
        stem = Path(rel).stem
        link = out / "images" / split / f"{stem}{src.suffix}"
        if not link.exists():
            link.symlink_to(src.resolve())
        lines = to_yolo_lines(ann[rel]["boxes"], w, h)
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    log.info("%s: %d images", split, len(items))


if __name__ == "__main__":
    cfg = load_config()
    wider = PROJECT_ROOT / cfg["paths"]["wider"]
    out = PROJECT_ROOT / cfg["paths"]["yolo"]
    train_ann = read_wider_annotations(wider / "wider_face_split" / "wider_face_train_bbx_gt.txt")
    val_ann = read_wider_annotations(wider / "wider_face_split" / "wider_face_val_bbx_gt.txt")

    names = sorted(train_ann)
    splits = split_by_group(names, [event_from_path(n) for n in names], cfg["data"]["split"], cfg["seed"])
    for split, items in splits.items():
        export(items, train_ann, wider / "WIDER_train" / "images", out, split)
    export(sorted(val_ann), val_ann, wider / "WIDER_val" / "images", out, "test")
    log.info("dataset file: %s", write_dataset_yaml(out, out / "wider.yaml"))
