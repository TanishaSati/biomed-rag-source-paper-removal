import torch
torch.set_num_threads(2)

from src.config import DATA_PROCESSED
from src.retriever import DenseRetriever
from src.utils import load_jsonl, save_jsonl

questions = load_jsonl(DATA_PROCESSED / "pubmedqa_eval.jsonl")
retr = DenseRetriever()
hits = retr.search_batch([q["question"] for q in questions], k=10)

out = []
for q, h in zip(questions, hits):
    out.append({
        "pubid": q["pubid"],
        "question": q["question"],
        "label": q["label"],
        "retrieved": [{"pmid": x["pmid"], "text": x["text"], "score": x["score"]} for x in h],
    })

save_jsonl(out, DATA_PROCESSED / "rag_contexts_k10.jsonl")
print("Saved", len(out), "questions with top-10 chunks each")
print("Gold paper in top-5:",
      round(sum(any(x["pmid"] == o["pubid"] for x in o["retrieved"][:5]) for o in out) / len(out), 3))