import json
import os
import matplotlib.pyplot as plt
import numpy as np

plt.style.use(os.path.expanduser("~/report-kit/styles/report.mplstyle"))

with open("../demo_assets/expression_eval.json", encoding="utf-8") as f:
    data = json.load(f)

emos = data["emotions"]
cm = np.array(data["confusion_matrix"], dtype=float)
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2))

im = ax1.imshow(cm_norm, cmap="YlOrRd", vmin=0.0, vmax=1.0)
ax1.set_xticks(range(len(emos)))
ax1.set_yticks(range(len(emos)))
ax1.set_xticklabels([e.capitalize() for e in emos], rotation=28, ha="right", fontsize=8)
ax1.set_yticklabels([e.capitalize() for e in emos], fontsize=8)
ax1.set_xlabel("Predicted Class")
ax1.set_ylabel("True Class")
ax1.set_title(f"Confusion Matrix (Acc={data['accuracy']*100:.2f}%)")
ax1.grid(False)
for r in range(len(emos)):
    for c in range(len(emos)):
        val = cm_norm[r, c]
        ax1.text(c, r, f"{val:.2f}", ha="center", va="center",
                 color="white" if val > 0.55 else "black", fontsize=7.5)

for e in emos:
    roc = data["roc_per_class"][e]
    ax2.plot(roc["fpr"], roc["tpr"], linewidth=1.6,
             label=f"{e.capitalize()} ({roc['auc']:.3f})")
ax2.plot([0, 1], [0, 1], "k--", linewidth=0.9, alpha=0.6)
ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.set_title(f"One-vs-Rest ROC (n={data['test_samples']})")
ax2.legend(loc="lower right", fontsize=7.5)

fig.tight_layout()
for ext in ("svg", "png", "pdf"):
    fig.savefig(f"figures/expression_eval.{ext}")
