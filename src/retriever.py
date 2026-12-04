import torch
torch.set_num_threads(2)



import torch
torch.set_num_threads(2)

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.config import DATA_CORPUS, INDEX_DIR, EMBED_MODEL
from src.utils import load_jsonl

# bge models work best with this prefix on the QUERY only (not on documents)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    def __init__(self, model_name=EMBED_MODEL):
        tag = model_name.split("/")[-1]
        self.model = SentenceTransformer(model_name, device="cpu")
        self.index = faiss.read_index(str(INDEX_DIR / f"faiss_{tag}.index"))
        self.chunks = load_jsonl(DATA_CORPUS / "chunks.jsonl")
        self.prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def search(self, query, k=5):
        return self.search_batch([query], k)[0]

    def search_batch(self, queries, k=5):
        q = self.model.encode(
            [self.prefix + x for x in queries],
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=32,
        ).astype("float32")
        scores, ids = self.index.search(q, k)
        results = []
        for row_scores, row_ids in zip(scores, ids):
            results.append([
                {**self.chunks[i], "score": float(s)}
                for s, i in zip(row_scores, row_ids) if i >= 0
            ])
        return results