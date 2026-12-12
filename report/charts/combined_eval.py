import json
import os
import matplotlib.pyplot as plt
import numpy as np

plt.style.use(os.path.expanduser("~/report-kit/styles/report.mplstyle"))

with open("../outputs/combined_benchmark.json", encoding="utf-8") as f:
    data = json.load(f)["summary"]

keys = [
    ("weapon_any_rate", "Weapon"),
    ("mcov_high_rate", "MCOV"),
    ("pose_violence_rate", "Pose Viol."),
    ("expression_agg_rate", "Expr. Aggr."),
    ("following_rate", "Following"),
]

norm_vals = [data["trigger_rates_normal"][k] * 100.0 for k, _ in keys]
threat_vals = [data["trigger_rates_threat"][k] * 100.0 for k, _ in keys]
labels = [lbl for _, lbl in keys]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1))

x = np.arange(len(labels))
w = 0.36
ax1.bar(x - w / 2, norm_vals, width=w, label="Normal Clips (n=150)")
ax1.bar(x + w / 2, threat_vals, width=w, label="Threat Clips (n=150)")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
ax1.set_ylabel("Clip Trigger Rate (%)")
ax1.set_ylim(0, 112)
ax1.set_title("Module Activation Rates (300 SCVD Clips)")
ax1.legend(loc="upper right", fontsize=8)

cm = np.array(data["confusion_matrix"], dtype=float)
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
ax2.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])
ax2.set_xticklabels(["Pred Normal", "Pred Threat"], fontsize=8.5)
ax2.set_yticklabels(["True Normal", "True Threat"], fontsize=8.5)
ax2.set_title(f"Fusion Matrix (Thresh={data['threshold']:.2f})")
ax2.grid(False)
for r in range(2):
    for c in range(2):
        cnt = int(cm[r, c])
        pct = cm_norm[r, c] * 100.0
        ax2.text(c, r, f"{cnt}\n({pct:.1f}%)", ha="center", va="center",
                 color="white" if cm_norm[r, c] > 0.55 else "black", fontsize=9)

fig.tight_layout()
for ext in ("svg", "png", "pdf"):
    fig.savefig(f"figures/combined_eval.{ext}")
