import torch
torch.set_num_threads(2)

import re, json
import numpy as np
from rank_bm25 import BM25Okapi

from src.config import DATA_PROCESSED, RESULTS_DIR
from src.retriever import DenseRetriever
from src.utils import load_jsonl

STOP = set("a an and are as at be by for from has have in is it of on or that the this to was were "
           "with what which who does do did can could should would will not".split())
def tokenize(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]

questions = load_jsonl(DATA_PROCESSED / "pubmedqa_eval.jsonl")
qtexts = [q["question"] for q in questions]

retr = DenseRetriever()
chunks = retr.chunks
cid2i = {c["chunk_id"]: i for i, c in enumerate(chunks)}
print("Building BM25 over", len(chunks), "chunks...")
bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

TOP = 100
dense_hits = retr.search_batch(qtexts, k=TOP)
dense_lists = [[cid2i[h["chunk_id"]] for h in hits] for hits in dense_hits]

bm25_lists = []
for i, q in enumerate(qtexts):
    s = bm25.get_scores(tokenize(q))
    bm25_lists.append(list(np.argsort(-s)[:TOP]))
    if i % 200 == 0:
        print("BM25 queries:", i, "/", len(qtexts), flush=True)

def rrf(a, b, k=60):
    sc = {}
    for lst in (a, b):
        for r, idx in enumerate(lst):
            sc[idx] = sc.get(idx, 0) + 1 / (k + r + 1)
    return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])]

hybrid_lists = [rrf(d, b) for d, b in zip(dense_lists, bm25_lists)]

def doc_rank(chunk_idx_list, gold):
    seen = []
    for i in chunk_idx_list:
        p = chunks[i]["pmid"]
        if p not in seen:
            seen.append(p)
    return seen.index(gold) + 1 if gold in seen else None

report = {}
print(f"\n{'Method':10s} R@1    R@3    R@5    R@10   MRR")
for name, lists in [("BM25", bm25_lists), ("Dense", dense_lists), ("Hybrid", hybrid_lists)]:
    ranks = [doc_rank(l, q["pubid"]) for l, q in zip(lists, questions)]
    row = {f"recall@{k}": float(np.mean([1 if (r and r <= k) else 0 for r in ranks])) for k in (1, 3, 5, 10)}
    row["MRR"] = float(np.mean([1 / r if r else 0 for r in ranks]))
    report[name] = row
    print(f"{name:10s} {row['recall@1']:.3f}  {row['recall@3']:.3f}  {row['recall@5']:.3f}  "
          f"{row['recall@10']:.3f}  {row['MRR']:.3f}")

out = RESULTS_DIR / "ablations"
out.mkdir(parents=True, exist_ok=True)
json.dump(report, open(out / "retrieval_methods.json", "w"), indent=2)
print("Saved results/ablations/retrieval_methods.json")