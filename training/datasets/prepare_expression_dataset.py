"""Prepare real facial expression datasets from Hugging Face (CK+ and RAF-DB) for Paper 1 training.

Zero synthetic data is used. Maps labels onto the 6 Paper 1 emotions:
['anger', 'disgust', 'fear', 'joy', 'sad', 'surprise']
"""

from __future__ import annotations

import argparse
from pathlib import Path

LABEL_MAP = {
    "anger": "anger",
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "happy": "joy",
    "happiness": "joy",
    "joy": "joy",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "surprised": "surprise",
}


def _export_hf_expression(repo_id: str, out_root: Path, prefix: str, max_samples: int | None = None) -> int:
    from datasets import load_dataset

    ds = load_dataset(repo_id)
    count = 0
    for split_name in ds:
        split_ds = ds[split_name]
        lbl_feat = split_ds.features.get("label")
        names = getattr(lbl_feat, "names", None)
        for idx, row in enumerate(split_ds):
            if max_samples is not None and count >= max_samples:
                break
            raw_lbl = row["label"]
            if names is not None and isinstance(raw_lbl, int) and raw_lbl < len(names):
                lbl_str = str(names[raw_lbl]).strip().lower()
            else:
                lbl_str = str(raw_lbl).strip().lower()
            mapped = LABEL_MAP.get(lbl_str)
            if mapped is None:
                continue
            dst_dir = out_root / mapped
            dst_dir.mkdir(parents=True, exist_ok=True)
            img = row["image"].convert("RGB")
            img.save(dst_dir / f"{prefix}_{split_name}_{idx:06d}.jpg", quality=95)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Export real CK+ and RAF-DB face datasets from Hugging Face")
    parser.add_argument("--out-dir", default="data/expressions_real", help="Output folder with <emotion>/*.jpg")
    parser.add_argument("--include-ckplus", action="store_true", help="Include AlirezaF138/ckplus-dataset")
    parser.add_argument("--include-rafdb", action="store_true", help="Include deanngkl/raf-db-7emotions")
    parser.add_argument("--max-rafdb", type=int, default=6000, help="Cap RAF-DB real samples if desired")
    args = parser.parse_args()

    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    total = 0
    if args.include_ckplus:
        n = _export_hf_expression("AlirezaF138/ckplus-dataset", out_root, "ckplus")
        print(f"Exported CK+ real images: {n}")
        total += n
    if args.include_rafdb:
        n = _export_hf_expression("deanngkl/raf-db-7emotions", out_root, "rafdb", max_samples=args.max_rafdb)
        print(f"Exported RAF-DB real images: {n}")
        total += n
    print(f"Total real facial expression images in {out_root}: {total}")


if __name__ == "__main__":
    main()
