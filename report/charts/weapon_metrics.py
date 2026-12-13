import csv
import json
import os
import matplotlib.pyplot as plt
import numpy as np

plt.style.use(os.path.expanduser("~/report-kit/styles/report.mplstyle"))

epochs, map50, map50_95, prec_tr, rec_tr = [], [], [], [], []
with open("../demo_assets/weapon_results.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        epochs.append(int(row["epoch"]))
        prec_tr.append(float(row["metrics/precision(B)"]))
        rec_tr.append(float(row["metrics/recall(B)"]))
        map50.append(float(row["metrics/mAP50(B)"]))
        map50_95.append(float(row["metrics/mAP50-95(B)"]))

with open("../demo_assets/weapon_eval.json", encoding="utf-8") as f:
    weval = json.load(f)

classes = ["gun", "knife", "blunt_object"]
class_labels = ["Gun", "Knife", "Blunt Object"]
metric_keys = ["precision", "recall", "map50", "map50_95"]
metric_names = ["Precision", "Recall", "mAP@50", "mAP@50-95"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1))

ax1.plot(epochs, map50, label="Val mAP@50", linewidth=1.8)
ax1.plot(epochs, map50_95, label="Val mAP@50-95", linewidth=1.6, linestyle="--")
ax1.plot(epochs, prec_tr, label="Precision", linewidth=1.3, alpha=0.85)
ax1.plot(epochs, rec_tr, label="Recall", linewidth=1.3, alpha=0.85)
ax1.set_xlabel("Training Epoch")
ax1.set_ylabel("Score")
ax1.set_title(f"YOLOv8m Training Progression ({len(epochs)} Epochs)")
ax1.set_ylim(0, 1.0)
ax1.legend(loc="lower right", fontsize=8)

x = np.arange(len(classes))
width = 0.19
for idx, (mkey, mname) in enumerate(zip(metric_keys, metric_names)):
    vals = [weval["per_class"][c][mkey] for c in classes]
    ax2.bar(x + (idx - 1.5) * width, vals, width=width, label=mname)

ax2.set_xticks(x)
ax2.set_xticklabels(class_labels)
ax2.set_ylim(0, 1.05)
ax2.set_ylabel("Score")
ax2.set_title(f"Held-Out Zenodo Eval (n={weval['images']})")
ax2.legend(loc="lower right", fontsize=8, ncol=2)

fig.tight_layout()
for ext in ("svg", "png", "pdf"):
    fig.savefig(f"figures/weapon_metrics.{ext}")
