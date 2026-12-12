"""Prepare real-world Indian-context weapon dataset (gun, knife, blunt_object) in YOLO format.

Zero synthetic data is generated or mixed in. Sources:
1. Zenodo Dangerous Items (record 16422779): real gun, rifle, knife, machete, baseball bat + negatives
2. Hugging Face Subh775/WeaponDetection_Grouped: real gun & knife images
3. Local Roboflow YOLOv8 zip(s) or local real Indian blunt-weapon YOLO dir (lathi/stick, iron rod)
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

CLASS_NAMES = ["gun", "knife", "blunt_object"]
LABEL_REMAP = {
    "gun": 0,
    "pistol": 0,
    "handgun": 0,
    "rifle": 0,
    "firearm": 0,
    "knife": 1,
    "blade": 1,
    "machete": 1,
    "dagger": 1,
    "blunt_object": 2,
    "stick": 2,
    "lathi": 2,
    "iron_rod": 2,
    "rod": 2,
    "bat": 2,
    "baseball bat": 2,
    "baseball_bat": 2,
}

ZENODO_DANGEROUS_ITEMS_URL = "https://zenodo.org/api/records/16422779/files/Dangerous%20Items.zip/content"
ZENODO_CLASS_NAMES = ["machete", "knife", "baseball_bat", "rifle", "gun"]


def _ensure_dirs(root: Path) -> None:
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)


def _export_hf_dataset(out_root: Path, max_samples: int | None = None) -> int:
    from datasets import load_dataset

    ds = load_dataset("Subh775/WeaponDetection_Grouped")
    written = 0
    for split_src, split_dst in (("train", "train"), ("validation", "val"), ("test", "val")):
        if split_src not in ds:
            continue
        split_ds = ds[split_src]
        names = None
        if "objects" in split_ds.features and "category" in split_ds.features["objects"]:
            cat_feat = split_ds.features["objects"]["category"]
            inner = getattr(cat_feat, "feature", cat_feat)
            names = getattr(inner, "names", None)
        for idx, row in enumerate(split_ds):
            if max_samples is not None and written >= max_samples:
                break
            img = row["image"]
            w, h = img.size
            objs = row.get("objects", {})
            cats = objs.get("category", [])
            bboxes = objs.get("bbox", [])

            yolo_lines: list[str] = []
            corrupt = False
            for cat, box in zip(cats, bboxes):
                raw_name = names[cat].lower() if names and isinstance(cat, int) and cat < len(names) else str(cat).lower()
                mapped = LABEL_REMAP.get(raw_name)
                if mapped is None:
                    continue
                bx, by, bw, bh = [float(v) for v in box]
                if bx < 0 or by < 0 or bw <= 0 or bh <= 0 or bx + bw > w * 1.05 or by + bh > h * 1.05:
                    corrupt = True
                    break
                cx = max(0.0, min(1.0, (bx + bw * 0.5) / max(w, 1)))
                cy = max(0.0, min(1.0, (by + bh * 0.5) / max(h, 1)))
                nw = max(0.0, min(1.0, bw / max(w, 1)))
                nh = max(0.0, min(1.0, bh / max(h, 1)))
                if nw > 0.005 and nh > 0.005:
                    yolo_lines.append(f"{mapped} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            if corrupt or not yolo_lines:
                continue

            stem = f"hf_{split_src}_{idx:06d}"
            img.convert("RGB").save(out_root / "images" / split_dst / f"{stem}.jpg", quality=92)
            (out_root / "labels" / split_dst / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
            written += 1
    return written


def _import_yolo_tree(
    src_root: Path,
    out_root: Path,
    prefix: str,
    force_class_id: int | None = None,
    default_names: list[str] | None = None,
) -> int:
    """Import any YOLO directory (supports both images/{train,val} and {train,valid,test}/images layouts)."""
    yaml_candidates = list(src_root.rglob("data.yaml"))
    src_names: list[str] = list(default_names) if default_names else []
    base_dir = src_root
    if yaml_candidates:
        ycfg = yaml.safe_load(yaml_candidates[0].read_text(encoding="utf-8")) or {}
        raw_names = ycfg.get("names", [])
        if isinstance(raw_names, dict):
            src_names = [str(raw_names[k]) for k in sorted(raw_names.keys())]
        elif isinstance(raw_names, list):
            src_names = [str(x) for x in raw_names]
        base_dir = yaml_candidates[0].parent
    elif (src_root / "Dangerous Items").is_dir():
        base_dir = src_root / "Dangerous Items"

    split_pairs: list[tuple[Path, Path, str]] = [
        (base_dir / "images" / "train", base_dir / "labels" / "train", "train"),
        (base_dir / "images" / "val", base_dir / "labels" / "val", "val"),
        (base_dir / "images" / "valid", base_dir / "labels" / "valid", "val"),
        (base_dir / "images" / "test", base_dir / "labels" / "test", "val"),
        (base_dir / "train" / "images", base_dir / "train" / "labels", "train"),
        (base_dir / "valid" / "images", base_dir / "valid" / "labels", "val"),
        (base_dir / "val" / "images", base_dir / "val" / "labels", "val"),
        (base_dir / "test" / "images", base_dir / "test" / "labels", "val"),
    ]

    imported = 0
    seen_imgs: set[Path] = set()
    for img_dir, lbl_dir, dst_split in split_pairs:
        if not img_dir.exists() or not lbl_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path in seen_imgs or img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            seen_imgs.add(img_path)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            lines_out: list[str] = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    orig_id = int(float(parts[0]))
                    if force_class_id is not None:
                        cls_id = force_class_id
                    elif src_names and orig_id < len(src_names):
                        mapped = LABEL_REMAP.get(src_names[orig_id].strip().lower())
                        if mapped is None:
                            continue
                        cls_id = mapped
                    else:
                        if orig_id >= len(CLASS_NAMES):
                            continue
                        cls_id = orig_id
                    lines_out.append(f"{cls_id} {' '.join(parts[1:5])}")

            # Preserve empty-label negative background frames if label file existed
            if not lines_out and not (lbl_path.exists() and lbl_path.read_text(encoding="utf-8").strip() == ""):
                continue

            dst_stem = f"{prefix}_{imported:06d}"
            shutil.copy2(img_path, out_root / "images" / dst_split / f"{dst_stem}{img_path.suffix.lower()}")
            (out_root / "labels" / dst_split / f"{dst_stem}.txt").write_text(
                ("\n".join(lines_out) + "\n") if lines_out else "", encoding="utf-8"
            )
            imported += 1
    return imported


def _download_and_import_zenodo(out_root: Path, cache_dir: Path) -> int:
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "dangerous_items_zenodo.zip"
    if not zip_path.exists():
        print(f"Downloading Zenodo Dangerous Items (real dataset) to {zip_path}...")
        urllib.request.urlretrieve(ZENODO_DANGEROUS_ITEMS_URL, zip_path)
    with tempfile.TemporaryDirectory(dir=str(cache_dir)) as tmp:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)
        return _import_yolo_tree(Path(tmp), out_root, prefix="zen", default_names=ZENODO_CLASS_NAMES)


def _import_zip(zip_path: Path, out_root: Path, prefix: str) -> int:
    default_names = ZENODO_CLASS_NAMES if "dangerous_items" in zip_path.name.lower() else None
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)
        return _import_yolo_tree(Path(tmp), out_root, prefix=prefix, default_names=default_names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real-data Indian weapon YOLO dataset")
    parser.add_argument("--out-dir", default="data/weapons_indian", help="Output YOLO dataset directory")
    parser.add_argument("--download-hf", action="store_true", help="Download Subh775/WeaponDetection_Grouped from HF")
    parser.add_argument("--download-zenodo", action="store_true", help="Download Zenodo 16422779 Dangerous Items")
    parser.add_argument("--max-hf-samples", type=int, default=None, help="Optional cap on HF samples")
    parser.add_argument("--zip-yolo", action="append", default=[], help="Path(s) to real Roboflow/YOLO .zip datasets")
    parser.add_argument("--local-blunt-dir", default=None, help="Local YOLO dir of real Indian blunt-object (lathi/rod)")
    parser.add_argument("--local-extra-dir", default=None, help="Optional local real CCTV-Gun / SCVD YOLO dir")
    args = parser.parse_args()

    out_root = Path(args.out_dir).resolve()
    _ensure_dirs(out_root)

    total = 0
    if args.download_zenodo:
        n = _download_and_import_zenodo(out_root, out_root.parent / "_cache")
        print(f"Imported Zenodo Dangerous Items: {n}")
        total += n
    if args.download_hf:
        n = _export_hf_dataset(out_root, max_samples=args.max_hf_samples)
        print(f"Exported HF WeaponDetection_Grouped: {n}")
        total += n
    for i, zp in enumerate(args.zip_yolo):
        n = _import_zip(Path(zp), out_root, prefix=f"zip{i}")
        print(f"Imported zip {zp}: {n}")
        total += n
    if args.local_blunt_dir:
        n = _import_yolo_tree(Path(args.local_blunt_dir), out_root, prefix="blunt", force_class_id=2)
        print(f"Imported local blunt objects: {n}")
        total += n
    if args.local_extra_dir:
        n = _import_yolo_tree(Path(args.local_extra_dir), out_root, prefix="extra", force_class_id=None)
        print(f"Imported extra YOLO dir: {n}")
        total += n

    data_yaml = {
        "path": str(out_root),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_path = out_root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    print(f"Prepared real weapon dataset at {out_root} ({total} total samples). YAML: {yaml_path}")


if __name__ == "__main__":
    main()
