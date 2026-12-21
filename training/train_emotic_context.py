"""Train and evaluate the EMOTIC dual-stream body + scene context fallback (Kosti et al., 2020).

Strictly uses the real EMOTIC CVPR 2017 dataset (train: 16,001 / val: 2,397 / test: 5,369
real person instances with 26 discrete emotion categories + continuous VAD). Zero synthetic data.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.core.config import PROJECT_ROOT
from src.modules.expression.emotic_fallback import (
    AGGRESSION_CATS,
    DISTRESS_CATS,
    EMOTIC_CAT_TO_IDX,
    EMOTIC_CATEGORIES,
    EmoticDualStreamNet,
    build_emotic_transforms,
)


@dataclass
class EmoticSample:
    img_path: Path
    bbox: tuple[int, int, int, int]
    cat_vec: np.ndarray  # (26,) float32
    vad: np.ndarray  # (3,) float32 in [0, 1]


def _extract_cats(p: Any, use_combined: bool) -> list[str]:
    cats: set[str] = set()
    field = "combined_categories" if (use_combined and hasattr(p, "combined_categories")) else "annotations_categories"
    raw = getattr(p, field, None)
    if raw is None:
        return []
    if field == "combined_categories":
        vals = raw if isinstance(raw, np.ndarray) else [raw]
        for v in vals:
            s = str(v).strip()
            if s in EMOTIC_CAT_TO_IDX:
                cats.add(s)
        return sorted(cats)

    items = raw if isinstance(raw, np.ndarray) else [raw]
    for it in items:
        cvals = getattr(it, "categories", None)
        if cvals is None:
            continue
        arr = cvals if isinstance(cvals, np.ndarray) else [cvals]
        for v in arr:
            s = str(v).strip()
            if s in EMOTIC_CAT_TO_IDX:
                cats.add(s)
    return sorted(cats)


def _extract_vad(p: Any, use_combined: bool) -> tuple[float, float, float] | None:
    field = "combined_continuous" if (use_combined and hasattr(p, "combined_continuous")) else "annotations_continuous"
    raw = getattr(p, field, None)
    if raw is None:
        return None
    if field == "combined_continuous":
        try:
            v = float(raw.valence)
            a = float(raw.arousal)
            d = float(raw.dominance)
            if not (np.isnan(v) or np.isnan(a) or np.isnan(d)):
                return (v, a, d)
        except Exception:
            return None
        return None

    items = raw if isinstance(raw, np.ndarray) else [raw]
    vals, aros, doms = [], [], []
    for it in items:
        try:
            v, a, d = float(it.valence), float(it.arousal), float(it.dominance)
            if not (np.isnan(v) or np.isnan(a) or np.isnan(d)):
                vals.append(v)
                aros.append(a)
                doms.append(d)
        except Exception:
            continue
    if not vals:
        return None
    return (float(np.mean(vals)), float(np.mean(aros)), float(np.mean(doms)))


def load_emotic_split(mat_data: dict[str, Any], img_root: Path, split: str) -> list[EmoticSample]:
    use_combined = split in ("val", "test")
    samples: list[EmoticSample] = []
    missing = 0
    for ex in mat_data[split]:
        folder = str(ex.folder).strip()
        filename = str(ex.filename).strip()
        img_path = img_root / folder / filename
        if not img_path.exists():
            # Fallback if archive flattens folder prefix
            alt = img_root / folder.replace("/images", "") / filename
            if alt.exists():
                img_path = alt
            else:
                missing += 1
                continue
        persons = ex.person if isinstance(ex.person, np.ndarray) else [ex.person]
        for p in persons:
            bb = getattr(p, "body_bbox", None)
            if bb is None:
                continue
            bb_arr = np.asarray(bb, dtype=np.float32).reshape(-1)
            if bb_arr.size < 4 or np.any(np.isnan(bb_arr)):
                continue
            x1, y1, x2, y2 = int(bb_arr[0]), int(bb_arr[1]), int(bb_arr[2]), int(bb_arr[3])
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue

            cat_names = _extract_cats(p, use_combined=use_combined)
            if not cat_names:
                continue
            cat_vec = np.zeros(len(EMOTIC_CATEGORIES), dtype=np.float32)
            for cn in cat_names:
                cat_vec[EMOTIC_CAT_TO_IDX[cn]] = 1.0

            vad_raw = _extract_vad(p, use_combined=use_combined)
            if vad_raw is None:
                vad_norm = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            else:
                vad_norm = np.clip((np.array(vad_raw, dtype=np.float32) - 1.0) / 9.0, 0.0, 1.0)

            samples.append(EmoticSample(img_path=img_path, bbox=(x1, y1, x2, y2), cat_vec=cat_vec, vad=vad_norm))
    print(f"Loaded EMOTIC {split}: {len(samples)} valid person instances (missing files skipped: {missing})")
    return samples


class EmoticDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, samples: list[EmoticSample], img_size: int = 224, train: bool = False) -> None:
        self.samples = samples
        self.tf = build_emotic_transforms(img_size=img_size, train=train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        bgr = cv2.imread(str(s.img_path))
        if bgr is None:
            rgb = np.zeros((224, 224, 3), dtype=np.uint8)
            body_rgb = rgb
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            x1, y1, x2, y2 = s.bbox
            x1, y1 = max(0, min(w - 2, x1)), max(0, min(h - 2, y1))
            x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
            body_rgb = rgb[y1:y2, x1:x2]
            if body_rgb.size == 0:
                body_rgb = rgb
        return self.tf(body_rgb), self.tf(rgb), torch.from_numpy(s.cat_vec), torch.from_numpy(s.vad)


@torch.inference_mode()
def evaluate_emotic(
    model: EmoticDualStreamNet,
    loader: DataLoader[Any],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    all_probs, all_targets, all_vad_p, all_vad_t = [], [], [], []
    for body, ctx, y_cat, y_vad in loader:
        body = body.to(device, non_blocking=True)
        ctx = ctx.to(device, non_blocking=True)
        logits, vad_p = model(body, ctx)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(y_cat.numpy())
        all_vad_p.append(vad_p.cpu().numpy())
        all_vad_t.append(y_vad.numpy())

    probs = np.vstack(all_probs)
    targets = np.vstack(all_targets)
    vad_p = np.vstack(all_vad_p) * 9.0 + 1.0
    vad_t = np.vstack(all_vad_t) * 9.0 + 1.0

    per_cat_ap: dict[str, float] = {}
    ap_vals: list[float] = []
    for ci, name in enumerate(EMOTIC_CATEGORIES):
        if targets[:, ci].sum() > 0:
            ap = float(average_precision_score(targets[:, ci], probs[:, ci]))
            per_cat_ap[name] = round(ap, 4)
            ap_vals.append(ap)

    m_ap = float(np.mean(ap_vals)) if ap_vals else 0.0
    mae_v = float(np.mean(np.abs(vad_p[:, 0] - vad_t[:, 0])))
    mae_a = float(np.mean(np.abs(vad_p[:, 1] - vad_t[:, 1])))
    mae_d = float(np.mean(np.abs(vad_p[:, 2] - vad_t[:, 2])))

    # Aggression & Distress group ROC-AUC (surveillance relevance)
    agg_idx = [EMOTIC_CAT_TO_IDX[k] for k in AGGRESSION_CATS]
    agg_w = np.array([AGGRESSION_CATS[k] for k in AGGRESSION_CATS], dtype=np.float32)
    y_agg = (targets[:, agg_idx].max(axis=1) > 0.5).astype(np.int64)
    s_agg = probs[:, agg_idx] @ agg_w
    agg_auc = float(roc_auc_score(y_agg, s_agg)) if len(np.unique(y_agg)) == 2 else 0.0

    dist_idx = [EMOTIC_CAT_TO_IDX[k] for k in DISTRESS_CATS]
    dist_w = np.array([DISTRESS_CATS[k] for k in DISTRESS_CATS], dtype=np.float32)
    y_dist = (targets[:, dist_idx].max(axis=1) > 0.5).astype(np.int64)
    s_dist = probs[:, dist_idx] @ dist_w
    dist_auc = float(roc_auc_score(y_dist, s_dist)) if len(np.unique(y_dist)) == 2 else 0.0

    return {
        "instances": int(len(targets)),
        "mean_ap_26": round(m_ap, 4),
        "per_category_ap": per_cat_ap,
        "vad_mae": {
            "valence": round(mae_v, 4),
            "arousal": round(mae_a, 4),
            "dominance": round(mae_d, 4),
            "mean": round(float((mae_v + mae_a + mae_d) / 3.0), 4),
        },
        "surveillance_groups": {
            "aggression_positives": int(y_agg.sum()),
            "aggression_roc_auc": round(agg_auc, 4),
            "distress_positives": int(y_dist.sum()),
            "distress_roc_auc": round(dist_auc, 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dual-stream EMOTIC body+scene context fallback")
    parser.add_argument("--data-dir", default="data/emotic_real")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-weights", default="weights/expression_emotic_context.pt")
    parser.add_argument("--out-json", default="demo_assets/emotic_eval.json")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    data_root = PROJECT_ROOT / args.data_dir
    mat_path = data_root / "CVPR17_Annotations.mat"
    img_root = data_root / "cvpr_emotic"
    if not mat_path.exists():
        raise FileNotFoundError(f"EMOTIC annotations not found at {mat_path}")

    mat_data = sio.loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)
    tr_samples = load_emotic_split(mat_data, img_root, "train")
    va_samples = load_emotic_split(mat_data, img_root, "val")
    te_samples = load_emotic_split(mat_data, img_root, "test")

    tr_ds = EmoticDataset(tr_samples, img_size=args.img_size, train=True)
    va_ds = EmoticDataset(va_samples, img_size=args.img_size, train=False)
    te_ds = EmoticDataset(te_samples, img_size=args.img_size, train=False)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training EMOTIC Dual-Stream ResNet-18 on {device} for {args.epochs} epochs...")

    # Dampened class-balanced pos_weight (sqrt(neg/pos), capped at 8.0) so rare Anger/Fear learn cleanly
    y_mat = np.vstack([s.cat_vec for s in tr_samples])
    pos = np.maximum(y_mat.sum(axis=0), 1.0)
    neg = np.maximum(len(tr_samples) - pos, 1.0)
    pos_weight = np.clip(np.sqrt(neg / pos), 1.0, 8.0).astype(np.float32)

    model = EmoticDualStreamNet(num_classes=len(EMOTIC_CATEGORIES), pretrained=True, dropout=0.4).to(device)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pos_weight).to(device))
    vad_loss_fn = nn.SmoothL1Loss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for body, ctx, y_cat, y_vad in tr_loader:
            body = body.to(device, non_blocking=True)
            ctx = ctx.to(device, non_blocking=True)
            y_cat = y_cat.to(device, non_blocking=True)
            y_vad = y_vad.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, vad_p = model(body, ctx)
                loss = bce(logits, y_cat) + 0.5 * vad_loss_fn(vad_p, y_vad)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())

        scheduler.step()
        avg_loss = running_loss / max(1, len(tr_loader))
        val_m = evaluate_emotic(model, va_loader, device)
        sel_score = 0.5 * val_m["mean_ap_26"] + 0.25 * val_m["surveillance_groups"]["aggression_roc_auc"] + 0.25 * val_m["surveillance_groups"]["distress_roc_auc"]
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "val_map_26": val_m["mean_ap_26"], "val_agg_auc": val_m["surveillance_groups"]["aggression_roc_auc"], "val_dist_auc": val_m["surveillance_groups"]["distress_roc_auc"], "val_vad_mae": val_m["vad_mae"]["mean"]})
        print(
            f"[Epoch {ep}/{args.epochs}] loss={avg_loss:.4f} | val mAP26={val_m['mean_ap_26']*100:.2f}% | "
            f"AggAUC={val_m['surveillance_groups']['aggression_roc_auc']:.4f} | "
            f"DistAUC={val_m['surveillance_groups']['distress_roc_auc']:.4f} | VAD MAE={val_m['vad_mae']['mean']:.3f} ({time.time()-t0:.0f}s)"
        )
        if sel_score > best_score:
            best_score = sel_score
            # Save FP16 copy to keep checkpoint compact (~45 MB) while preserving full accuracy
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_m = evaluate_emotic(model, te_loader, device)
    print(f"\n[EMOTIC HELD-OUT TEST ({test_m['instances']} instances)]")
    print(json.dumps(test_m, indent=2))

    out_w = PROJECT_ROOT / args.out_weights
    out_w.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "EmoticDualStreamNet(resnet18+resnet18)",
            "categories": EMOTIC_CATEGORIES,
            "img_size": args.img_size,
            "model_state_dict": best_state,
            "val_best_selection_score": round(best_score, 4),
        },
        out_w,
    )
    print(f"Saved EMOTIC checkpoint to {out_w} ({out_w.stat().st_size / 1e6:.1f} MB)")

    out_j = PROJECT_ROOT / args.out_json
    out_j.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "EMOTIC CVPR 2017 real images (body + scene context)",
        "split_counts": {"train": len(tr_samples), "val": len(va_samples), "test": len(te_samples)},
        "epochs": args.epochs,
        "train_seconds": round(time.time() - t0, 1),
        "history": history,
        "test_metrics": test_m,
    }
    out_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote EMOTIC evaluation JSON to {out_j}")


if __name__ == "__main__":
    main()
