import matplotlib
matplotlib.use("Agg")

import json
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from scipy.stats import binomtest
from sklearn.metrics import f1_score

L = ["yes", "no", "maybe"]
rng = np.random.default_rng(42)

def load(p):
    return {r["pubid"]: r for r in map(json.loads, open(p, encoding="utf-8"))}

base = load("results/baseline/full_baseline_C2.jsonl")
k5 = load("results/rag/full_rag_k5_C2.jsonl")
nog = load("results/ablations/full_rag_k5_nogold_C2.jsonl")
k1 = load("results/ablations/sub300_rag_k1_C2.jsonl")
k3 = load("results/ablations/sub300_rag_k3_C2.jsonl")
k10 = load("results/ablations/sub300_rag_k10_C2.jsonl")
sub = set(json.load(open("results/ablations/eval_subset300.json")))

def stats(d, ids):
    ids = sorted(ids)
    y = np.array([d[i]["label"] for i in ids]); p = np.array([d[i]["pred"] for i in ids])
    c = (y == p)
    accs = [c[rng.integers(0, len(c), len(c))].mean() for _ in range(1000)]
    lo, hi = np.percentile(accs, [2.5, 97.5])
    mf = f1_score(y, p, labels=L, average="macro", zero_division=0)
    return c.mean(), lo, hi, mf

all_ids = set(base)
print("=== FULL SET (999) ===")
rows = []
for name, d in [("Baseline (no retrieval)", base), ("RAG k=5", k5), ("RAG k=5, gold removed", nog)]:
    a, lo, hi, mf = stats(d, all_ids)
    rows.append((name, a, lo, hi)); print(f"{name:26s} acc {a:.3f} [{lo:.3f}, {hi:.3f}]  macroF1 {mf:.3f}")

print("\n=== 300-QUESTION SUBSET (k sweep) ===")
sweep = []
for name, d in [("k=1", k1), ("k=3", k3), ("k=5", k5), ("k=10", k10)]:
    a, lo, hi, mf = stats(d, sub)
    sweep.append((name, a, lo, hi)); print(f"{name:6s} acc {a:.3f} [{lo:.3f}, {hi:.3f}]  macroF1 {mf:.3f}")
bl = stats(base, sub)
print(f"Baseline on subset: {bl[0]:.3f}")

def mcnemar(a, b, ids, la, lb):
    ids = sorted(ids)
    ca = np.array([a[i]["pred"] == a[i]["label"] for i in ids])
    cb = np.array([b[i]["pred"] == b[i]["label"] for i in ids])
    x, z = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(x, x + z, 0.5).pvalue if x + z else 1.0
    print(f"McNemar {la} vs {lb}: {la}-only correct={x}, {lb}-only correct={z}, p={p:.2e}")

print("\n=== PAIRED TESTS ===")
mcnemar(k5, nog, all_ids, "RAG k5", "gold-removed")
mcnemar(nog, base, all_ids, "gold-removed", "baseline")
mcnemar(k1, k10, sub, "k=1", "k=10")
mcnemar(k1, k5, sub, "k=1", "k=5")

print("\n=== PREDICTION DISTRIBUTION (full set) ===")
true_c = Counter(base[i]["label"] for i in all_ids)
print("True labels      :", dict(true_c))
for name, d in [("Baseline", base), ("RAG k=5", k5), ("Gold removed", nog)]:
    print(f"{name:17s}:", dict(Counter(d[i]["pred"] for i in all_ids)))

print("\n=== ACCURACY BY TRUE LABEL ===")
for name, d in [("Baseline", base), ("RAG k=5", k5), ("Gold removed", nog)]:
    out = []
    for lab in ("yes", "no"):
        ids = [i for i in all_ids if d[i]["label"] == lab]
        out.append(f"{lab}: {np.mean([d[i]['pred'] == lab for i in ids]):.3f}")
    print(f"{name:14s}", " | ".join(out))

# --- figure ---
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
names = [r[0].replace(", ", ",\n").replace(" (", "\n(") for r in rows]
v = [r[1] for r in rows]; e = np.array([[r[1] - r[2], r[3] - r[1]] for r in rows]).T
ax[0].bar(names, v, yerr=e, capsize=5, color=["#999999", "#2a7ab9", "#c0504d"])
for i, val in enumerate(v): ax[0].text(i, val + 0.04, f"{val:.3f}", ha="center")
ax[0].axhline(0.552, ls="--", color="red", lw=1); ax[0].set_ylim(0, 1)
ax[0].set_title("Effect of the source paper (999 questions)"); ax[0].set_ylabel("Accuracy")

v = [s[1] for s in sweep]; e = np.array([[s[1] - s[2], s[3] - s[1]] for s in sweep]).T
ax[1].errorbar(range(4), v, yerr=e, marker="o", capsize=5, color="#2a7ab9")
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([s[0] for s in sweep])
ax[1].axhline(bl[0], ls="--", color="gray", label="Baseline (subset)")
ax[1].set_ylim(0.4, 0.85); ax[1].set_title("Context size k (300 questions)")
ax[1].set_xlabel("Retrieved chunks in prompt"); ax[1].legend()
plt.tight_layout(); plt.savefig("results/phase9_summary.png", dpi=200)
print("\nSaved results/phase9_summary.png")