import json
import os
import matplotlib.pyplot as plt
import numpy as np

plt.style.use(os.path.expanduser("~/report-kit/styles/report.mplstyle"))

with open("../demo_assets/emotic_eval.json", encoding="utf-8") as f:
    data = json.load(f)

hist = data["history"]
eps = [h["epoch"] for h in hist]
map26 = [h["val_map_26"] * 100.0 for h in hist]
agg_auc = [h["val_agg_auc"] for h in hist]
dist_auc = [h["val_dist_auc"] for h in hist]

per_ap = data["test_metrics"]["per_category_ap"]
focus = ["Anger", "Annoyance", "Disapproval", "Fear", "Sadness", "Suffering", "Pain", "Happiness", "Engagement"]
focus = [c for c in focus if c in per_ap]
ap_vals = [per_ap[c] * 100.0 for c in focus]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1))

ax1.plot(eps, map26, "o-", linewidth=1.8, markersize=4, label="Val mAP-26 (%)")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Validation mAP-26 (%)")
ax1.set_title("EMOTIC Validation Convergence")
ax1.set_xticks(eps)
ax1_r = ax1.twinx()
ax1_r.plot(eps, agg_auc, "s--", color="#dc2626", linewidth=1.4, markersize=3.5, label="Aggression AUC")
ax1_r.plot(eps, dist_auc, "^:", color="#7c3aed", linewidth=1.4, markersize=3.5, label="Distress AUC")
ax1_r.set_ylabel("Group ROC-AUC")
ax1_r.set_ylim(0.5, 0.9)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_r.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=6.5)

colors = ["#dc2626" if c in ("Anger", "Annoyance", "Disapproval") else "#7c3aed" if c in ("Fear", "Sadness", "Suffering", "Pain") else "#2563eb" for c in focus]
y_pos = np.arange(len(focus))
ax2.barh(y_pos, ap_vals, color=colors)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(focus, fontsize=7.5)
ax2.invert_yaxis()
ax2.set_xlabel("Test Average Precision (%)")
ax2.set_title(f"EMOTIC Held-Out AP (n={data['test_metrics']['instances']})")
for i, v in enumerate(ap_vals):
    ax2.text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=6.5)

fig.tight_layout()
for ext in ("svg", "png", "pdf"):
    fig.savefig(f"figures/emotic_eval.{ext}")
