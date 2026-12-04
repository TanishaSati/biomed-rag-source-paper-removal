import matplotlib
matplotlib.use("Agg")

import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from src.config import SEED

L = ["yes", "no", "maybe"]
rng = np.random.default_rng(SEED)

def load(p):
    return {r["pubid"]: r for r in map(json.loads, open(p, encoding="utf-8"))}

base = load("results/baseline/full_baseline_C2.jsonl")
rag = load("results/rag/full_rag_k5_C2.jsonl")
pids = sorted(set(base) & set(rag))
y = np.array([base[p]["label"] for p in pids])
pb = np.array([base[p]["pred"] for p in pids])
pr = np.array([rag[p]["pred"] for p in pids])
n = len(pids)
print("Questions compared:", n)

def acc(a, b): return float(np.mean(a == b))
def mf1(a, b): return float(f1_score(a, b, labels=L, average="macro", zero_division=0))

# bootstrap 95% CI (1000 resamples)
B = 1000
res = {"Baseline": ([], []), "RAG": ([], []), "diff": []}
for _ in range(B):
    idx = rng.integers(0, n, n)
    ab, ar = acc(y[idx], pb[idx]), acc(y[idx], pr[idx])
    res["Baseline"][0].append(ab); res["RAG"][0].append(ar)
    res["Baseline"][1].append(mf1(y[idx], pb[idx])); res["RAG"][1].append(mf1(y[idx], pr[idx]))
    res["diff"].append(ar - ab)

def ci(v): return np.percentile(v, [2.5, 97.5])

print("\nSystem    Accuracy [95% CI]            Macro-F1 [95% CI]")
for name, p in [("Baseline", pb), ("RAG", pr)]:
    a_ci, f_ci = ci(res[name][0]), ci(res[name][1])
    print(f"{name:9s} {acc(y,p):.3f} [{a_ci[0]:.3f}, {a_ci[1]:.3f}]   "
          f"{mf1(y,p):.3f} [{f_ci[0]:.3f}, {f_ci[1]:.3f}]")
d_ci = ci(res["diff"])
print(f"\nAccuracy gain (RAG - Baseline): {acc(y,pr)-acc(y,pb):+.3f}  95% CI [{d_ci[0]:+.3f}, {d_ci[1]:+.3f}]")

# McNemar exact test (paired)
cb, cr = (pb == y), (pr == y)
b01 = int(np.sum(~cb & cr))      # RAG right, baseline wrong
b10 = int(np.sum(cb & ~cr))      # baseline right, RAG wrong
from scipy.stats import binomtest
p_val = binomtest(b01, b01 + b10, 0.5).pvalue
print(f"McNemar: RAG-only correct = {b01}, baseline-only correct = {b10}, p = {p_val:.2e}")

# retrieval success vs accuracy
ctx = {r["pubid"]: r for r in map(json.loads, open("data/processed/rag_contexts_k10.jsonl", encoding="utf-8"))}
gold = np.array([any(c["pmid"] == p for c in ctx[p]["retrieved"][:5]) for p in pids])
print(f"\nRAG accuracy, gold retrieved     : {acc(y[gold], pr[gold]):.3f} (n={gold.sum()})")
print(f"RAG accuracy, gold NOT retrieved : {acc(y[~gold], pr[~gold]):.3f} (n={(~gold).sum()})")
print(f"Baseline, gold retrieved / not   : {acc(y[gold], pb[gold]):.3f} / {acc(y[~gold], pb[~gold]):.3f}")

# comparison chart
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
x = np.arange(2); w = 0.35
vals = [[acc(y, pb), acc(y, pr)], [mf1(y, pb), mf1(y, pr)]]
errs = [[(acc(y, pb) - ci(res["Baseline"][0])[0], ci(res["Baseline"][0])[1] - acc(y, pb)),
         (acc(y, pr) - ci(res["RAG"][0])[0], ci(res["RAG"][0])[1] - acc(y, pr))],
        [(mf1(y, pb) - ci(res["Baseline"][1])[0], ci(res["Baseline"][1])[1] - mf1(y, pb)),
         (mf1(y, pr) - ci(res["RAG"][1])[0], ci(res["RAG"][1])[1] - mf1(y, pr))]]
for k, (title, v, e) in enumerate(zip(["Accuracy", "Macro-F1"], vals, errs)):
    ax[k].bar(["Baseline\n(no retrieval)", "RAG\n(top-5)"], v,
              yerr=np.array(e).T, capsize=6, color=["#999999", "#2a7ab9"])
    for i, val in enumerate(v):
        ax[k].text(i, val + 0.03, f"{val:.3f}", ha="center")
    ax[k].set_ylim(0, 1); ax[k].set_title(title)
ax[0].axhline(0.552, ls="--", color="red", lw=1)
ax[0].text(1.45, 0.565, "majority class", color="red", ha="right", fontsize=8)
fig.suptitle("Qwen2.5-7B on PubMedQA (999 questions), 95% bootstrap CI")
plt.tight_layout()
plt.savefig("results/phase7_comparison.png", dpi=200)
print("\nSaved: results/phase7_comparison.png")