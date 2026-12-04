import matplotlib
matplotlib.use("Agg")      # no GUI window; just save image files

import sys, json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             accuracy_score, f1_score)

path = sys.argv[1]                       # e.g. results/baseline/baseline_dev100.jsonl
title = sys.argv[2] if len(sys.argv) > 2 else "Results"
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
y_true = [r["label"] for r in rows]
y_pred = [r["pred"] for r in rows]
L = ["yes", "no", "maybe"]

cm = confusion_matrix(y_true, y_pred, labels=L)
cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=L, zero_division=0)
acc = accuracy_score(y_true, y_pred)
mf1 = f1_score(y_true, y_pred, labels=L, average="macro", zero_division=0)

fig, ax = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle(f"{title}  |  Accuracy {acc:.3f}  |  Macro-F1 {mf1:.3f}", fontsize=14, weight="bold")

# 1. confusion matrix (counts)
a = ax[0, 0]
a.imshow(cm, cmap="Blues")
a.set_title("Confusion matrix (counts)")
for i in range(3):
    for j in range(3):
        a.text(j, i, cm[i, j], ha="center", va="center",
               color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
a.set_xticks(range(3)); a.set_xticklabels(L); a.set_yticks(range(3)); a.set_yticklabels(L)
a.set_xlabel("Predicted"); a.set_ylabel("True")

# 2. row-normalised (recall view)
a = ax[0, 1]
a.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
a.set_title("Confusion matrix (% of each true class)")
for i in range(3):
    for j in range(3):
        a.text(j, i, f"{cmn[i, j]*100:.0f}%", ha="center", va="center",
               color="white" if cmn[i, j] > 0.5 else "black", fontsize=13)
a.set_xticks(range(3)); a.set_xticklabels(L); a.set_yticks(range(3)); a.set_yticklabels(L)
a.set_xlabel("Predicted"); a.set_ylabel("True")

# 3. per-class precision / recall / F1
a = ax[1, 0]
x = np.arange(3); w = 0.26
a.bar(x - w, p, w, label="Precision"); a.bar(x, r, w, label="Recall"); a.bar(x + w, f, w, label="F1")
a.set_xticks(x); a.set_xticklabels(L); a.set_ylim(0, 1.05)
a.set_title("Per-class metrics"); a.legend()

# 4. true vs predicted distribution
a = ax[1, 1]
tc = [y_true.count(l) for l in L]; pc = [y_pred.count(l) for l in L]
a.bar(x - 0.2, tc, 0.4, label="True labels"); a.bar(x + 0.2, pc, 0.4, label="Model predictions")
a.set_xticks(x); a.set_xticklabels(L); a.set_title("Label distribution: true vs predicted"); a.legend()

plt.tight_layout(rect=[0, 0, 1, 0.95])
out = path.replace(".jsonl", ".png")
plt.savefig(out, dpi=200)
print("Saved:", out)