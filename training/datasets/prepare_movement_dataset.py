"""Organize real surveillance video benchmarks (SCVD, RWF-2000, UMN, UCSD, BEHAVE) for Paper 2 training."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def collect_videos(src_dir: Path, dst_dir: Path, prefix: str) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            shutil.copy2(p, dst_dir / f"{prefix}_{count:04d}{p.suffix.lower()}")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real normal/abnormal CCTV video splits for Paper 2 MCOV-LR")
    parser.add_argument("--normal-src", required=True, help="Directory of real normal surveillance videos")
    parser.add_argument("--abnormal-src", required=True, help="Directory of real abnormal/violent/weaponized videos")
    parser.add_argument("--out-dir", default="data/movement_real", help="Output dataset root")
    args = parser.parse_args()

    out_root = Path(args.out_dir).resolve()
    n_norm = collect_videos(Path(args.normal_src), out_root / "normal", "norm")
    n_abn = collect_videos(Path(args.abnormal_src), out_root / "abnormal", "abn")
    print(f"Prepared real surveillance movement dataset at {out_root}: normal={n_norm}, abnormal={n_abn}")


if __name__ == "__main__":
    main()
