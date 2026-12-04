import torch
torch.set_num_threads(2)

import json
import numpy as np

from src.config import DATA_PROCESSED, RESULTS_DIR, EMBED_MODEL
from src.retriever import DenseRetriever
from src.utils import load_jsonl

questions = load_jsonl(DATA_PROCESSED / "pubmedqa_eval.jsonl")
retr = DenseRetriever()

KS = [1, 3, 5, 10, 20]
MAX_K = 50          # retrieve 50 chunks, then collapse to unique papers

all_hits = retr.search_batch([q["question"] for q in questions], k=MAX_K)

ranks = []          # rank (1-based) of the gold paper, or None
failures = []
for q, hits in zip(questions, all_hits):
    seen, rank = [], None
    for h in hits:
        if h["pmid"] not in seen:
            seen.append(h["pmid"])
    if q["pubid"] in seen:
        rank = seen.index(q["pubid"]) + 1
    ranks.append(rank)
    if rank is None or rank > 5:
        failures.append((q, seen[:3]))

report = {"model": EMBED_MODEL, "n_questions": len(questions)}
print(f"\nModel: {EMBED_MODEL} | questions: {len(questions)}")
print("-" * 40)
for k in KS:
    r = np.mean([1 if (x is not None and x <= k) else 0 for x in ranks])
    report[f"recall@{k}"] = round(float(r), 4)
    print(f"Recall@{k:<2}: {r:.3f}")
mrr = np.mean([1 / x if x else 0 for x in ranks])
report["MRR"] = round(float(mrr), 4)
print(f"MRR       : {mrr:.3f}")

out = RESULTS_DIR / "ablations"
out.mkdir(parents=True, exist_ok=True)
tag = EMBED_MODEL.split("/")[-1]
with open(out / f"retrieval_dense_{tag}.json", "w") as f:
    json.dump(report, f, indent=2)

print(f"\nGold paper NOT in top-5 for {len(failures)} questions. Examples:")
for q, top in failures[:3]:
    print("  Q:", q["question"])
    print("     gold:", q["pubid"], "| top-3 retrieved:", top)