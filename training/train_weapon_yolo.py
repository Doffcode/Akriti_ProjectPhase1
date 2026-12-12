"""Train/fine-tune YOLOv8 on the real Indian-context weapon dataset (gun, knife, blunt_object)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.core.config import PROJECT_ROOT, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Indian-context YOLOv8 weapon detector (real data only)")
    parser.add_argument("--data", default="data/weapons_indian/data.yaml", help="Path to YOLO data.yaml")
    parser.add_argument("--base-model", default="yolov8s.pt", help="Pretrained Ultralytics model")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out-weights", default="weights/weapon_indian_yolov8.pt")
    args = parser.parse_args()

    from ultralytics import YOLO

    device = resolve_device("auto")
    model = YOLO(args.base_model)
    # Disable synthetic compositing augmentations (mosaic=0, mixup=0, copy_paste=0)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        project=str(PROJECT_ROOT / "runs" / "weapon"),
        name="indian_yolov8",
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    out_path = PROJECT_ROOT / args.out_weights
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, out_path)
        print(f"Saved trained weapon model to {out_path}")


if __name__ == "__main__":
    main()
