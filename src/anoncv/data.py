"""Dataset handling: WIDER FACE annotations, split by event, YOLO label I/O.

Key methodological point: WIDER images are grouped in 61 event folders ("0--Parade",
"12--Group", ...). Images of the same event share people, places and lighting, so the
train/val split is done by event, never by single image. Otherwise validation leaks into training.
"""

from pathlib import Path

import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png"}

# Per-face attributes in the WIDER annotation file, after the 4 box numbers.
WIDER_ATTRS = ("blur", "expression", "illumination", "invalid", "occlusion", "pose")


def list_images(folder: str | Path) -> list[Path]:
    """All images in a folder (recursive), sorted for reproducibility."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXT)


def event_from_path(path: str | Path) -> str:
    """WIDER convention: '<event folder>/<image>.jpg', e.g. '0--Parade/0_Parade_marchingband_1_5.jpg'."""
    return Path(path).parent.name


def split_by_group(items: list, groups: list[str], ratios: dict[str, float], seed: int = 42) -> dict[str, list]:
    """Split items so that every group ends up in exactly one split.

    `ratios` maps split name -> fraction of the GROUPS (e.g. {"train": 0.85, "val": 0.15});
    the last split takes the remainder, so no group is ever dropped.
    """
    rng = np.random.default_rng(seed)
    unique = sorted(set(groups))
    rng.shuffle(unique)
    names = list(ratios)
    bounds, acc = [], 0.0
    for name in names[:-1]:
        acc += ratios[name]
        bounds.append(int(round(acc * len(unique))))
    assignment = {}
    for i, g in enumerate(unique):
        k = next((n for n, b in enumerate(bounds) if i < b), len(names) - 1)
        assignment[g] = names[k]
    out = {name: [] for name in names}
    for item, g in zip(items, groups):
        out[assignment[g]].append(item)
    return out


def read_wider_annotations(txt_path: str | Path, drop_invalid: bool = True) -> dict[str, dict[str, np.ndarray]]:
    """Parse wider_face_{train,val}_bbx_gt.txt.

    File format, repeated per image:
        <relative image path>
        <number of faces>
        x y w h blur expression illumination invalid occlusion pose     (one line per face)
    An image with 0 faces still has one line of zeros.

    Returns {relative path: {"boxes": (N, 4) float x1 y1 x2 y2, "attrs": (N, 6) int}}.
    Faces flagged invalid or with zero size are dropped.
    """
    lines = Path(txt_path).read_text().splitlines()
    out, i = {}, 0
    while i < len(lines):
        name = lines[i].strip()
        n = int(lines[i + 1])
        rows = [list(map(int, lines[i + 2 + k].split()[:10])) for k in range(max(n, 1))]
        i += 2 + max(n, 1)
        boxes, attrs = [], []
        for r in rows[:n]:
            x, y, w, h = r[:4]
            if w <= 0 or h <= 0 or (drop_invalid and r[7] == 1):
                continue
            boxes.append([x, y, x + w, y + h])
            attrs.append(r[4:10])
        out[name] = {"boxes": np.array(boxes, dtype=float).reshape(-1, 4),
                     "attrs": np.array(attrs, dtype=int).reshape(-1, 6)}
    return out


def to_yolo_lines(boxes: np.ndarray, img_w: int, img_h: int, class_id: int = 0) -> list[str]:
    """Absolute x1 y1 x2 y2 -> YOLO 'class cx cy w h' normalised in [0, 1]."""
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = np.clip([x1, x2], 0, img_w)
        y1, y2 = np.clip([y1, y2], 0, img_h)
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {(x2 - x1) / img_w:.6f} {(y2 - y1) / img_h:.6f}")
    return lines


def read_yolo_labels(label_path: str | Path, img_w: int, img_h: int) -> np.ndarray:
    """YOLO txt -> (N, 4) absolute x1 y1 x2 y2 (single class: face)."""
    path = Path(label_path)
    if not path.exists():
        return np.zeros((0, 4))
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        _, cx, cy, w, h = map(float, line.split()[:5])
        cx, cy, w, h = cx * img_w, cy * img_h, w * img_w, h * img_h
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.array(boxes, dtype=float).reshape(-1, 4)
