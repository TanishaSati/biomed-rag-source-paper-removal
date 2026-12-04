import pandas as pd

from src.config import (DATA_RAW, DATA_PROCESSED, DATA_CORPUS,
                        CHUNK_SIZE, CHUNK_OVERLAP)
from src.utils import load_jsonl, save_jsonl


def chunk_words(text, size, overlap):
    w = text.split()
    if len(w) <= size:
        return [text]
    step = size - overlap
    chunks = []
    for i in range(0, len(w), step):
        chunks.append(" ".join(w[i:i + size]))
        if i + size >= len(w):
            break
    return chunks


source = load_jsonl(DATA_PROCESSED / "pubmedqa_all.jsonl")
distract = load_jsonl(DATA_RAW / "pubmed_distractors.jsonl")

docs = {}
for r in source:                                    # source papers (no conclusion)
    docs[r["pubid"]] = {"pmid": r["pubid"], "text": r["context"], "is_source": True}
for r in distract:                                  # distractors
    if r["pmid"] not in docs:
        docs[r["pmid"]] = {"pmid": r["pmid"], "text": r["text"], "is_source": False}

# ---------- leakage check ----------
leaks = sum(1 for r in source if r["long_answer"][:80] in docs[r["pubid"]]["text"])
print("Leakage check: source docs containing their own conclusion:", leaks, "(should be 0)")

# ---------- chunk ----------
chunks = []
for d in docs.values():
    for j, c in enumerate(chunk_words(d["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
        chunks.append({
            "chunk_id": f'{d["pmid"]}_{j}',
            "pmid": d["pmid"],
            "text": c,
            "is_source": d["is_source"],
        })

save_jsonl(chunks, DATA_CORPUS / "chunks.jsonl")

df = pd.DataFrame(chunks)
df["words"] = df["text"].str.split().str.len()
print("\nDocuments       :", len(docs))
print("  source        :", sum(d["is_source"] for d in docs.values()))
print("  distractors   :", sum(not d["is_source"] for d in docs.values()))
print("Chunks          :", len(chunks))
print("Chunk words     :\n", df["words"].describe().round(1))
print("\nSample chunk:\n", chunks[1500]["text"][:400])
print("\nSaved -> data/corpus/chunks.jsonl")