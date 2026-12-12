import json
import os
import matplotlib.pyplot as plt

plt.style.use(os.path.expanduser("~/report-kit/styles/report.mplstyle"))

with open("../demo_assets/movement_eval.json", encoding="utf-8") as f:
    data = json.load(f)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1))

rc = data["roc_curve"]
ax1.plot(rc["fpr"], rc["tpr"], linewidth=1.9, label=f"MCOV-F2 LR (AUC={data['roc_auc']:.4f})")
ax1.plot([0, 1], [0, 1], "k--", linewidth=0.9, alpha=0.6)
ax1.set_xlabel("False Positive Rate")
ax1.set_ylabel("True Positive Rate")
ax1.set_title(f"SCFD Window ROC (n={data['test_windows']})")
ax1.legend(loc="lower right", fontsize=8)

sw = data["threshold_sweep"]
ax2.plot(sw["thresholds"], sw["accuracy"], marker="o", ms=3, linewidth=1.7, label="Accuracy")
ax2.plot(sw["thresholds"], sw["f1"], marker="s", ms=3, linewidth=1.7, label="Abnormal F1")
ax2.axvline(0.45, color="#d97706", linestyle="--", linewidth=1.2, label="Config Thresh (0.45)")
ax2.set_xlabel("Decision Threshold")
ax2.set_ylabel("Score")
ax2.set_title("Threshold Sensitivity Sweep")
ax2.set_ylim(0.3, 0.85)
ax2.legend(loc="lower left", fontsize=8)

fig.tight_layout()
for ext in ("svg", "png", "pdf"):
    fig.savefig(f"figures/movement_eval.{ext}")
