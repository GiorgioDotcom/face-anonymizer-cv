"""Fine-tune YOLOv8n on our WIDER FACE split (two phases, see anoncv/detection/deep.py).

Needs scripts/prepare_wider.py first. Output: models/best.pt, curves in logs/yolo/

Usage: python scripts/train_yolo.py
       python scripts/train_yolo.py --fraction 0.02     # quick check of the whole procedure
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anoncv.detection import deep  # noqa: E402
from anoncv.utils import PROJECT_ROOT, get_logger, load_config, set_seed  # noqa: E402

log = get_logger("train_yolo")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training images")
    ap.add_argument("--project", default=None, help="output folder (default logs/yolo)")
    ap.add_argument("--epochs", type=int, nargs=2, default=None, metavar=("FROZEN", "FULL"))
    ap.add_argument("--out", default=None, help="where to copy the best weights (default models/best.pt)")
    args = ap.parse_args()
    cfg = load_config()
    if args.epochs:
        cfg["deep"]["epochs_frozen"], cfg["deep"]["epochs_full"] = args.epochs
    set_seed(cfg["seed"])
    data = PROJECT_ROOT / cfg["paths"]["yolo"] / "wider.yaml"
    best = deep.finetune(data, cfg, args.project or str(PROJECT_ROOT / cfg["paths"]["logs"] / "yolo"), args.fraction)
    out = Path(args.out) if args.out else PROJECT_ROOT / cfg["paths"]["models"] / "best.pt"
    shutil.copy(best, out)
    log.info("saved %s", out)
