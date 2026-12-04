import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.config import DATA_CORPUS, INDEX_DIR, EMBED_MODEL, SEED
from src.utils import load_jsonl, set_seed

set_seed(SEED)
INDEX_DIR.mkdir(parents=True, exist_ok=True)
TAG = EMBED_MODEL.split("/")[-1]            # e.g. bge-small-en-v1.5

chunks = load_jsonl(DATA_CORPUS / "chunks.jsonl")
texts = [c["text"] for c in chunks]
print("Chunks to embed:", len(texts))

model = SentenceTransformer(EMBED_MODEL, device="cpu")
print("Model:", EMBED_MODEL, "| dim:", model.get_sentence_embedding_dimension())

t0 = time.time()
emb = model.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True,     # so inner product = cosine similarity
    show_progress_bar=True,
    convert_to_numpy=True,
).astype("float32")
print(f"Embedding took {(time.time() - t0) / 60:.1f} min")

np.save(INDEX_DIR / f"emb_{TAG}.npy", emb)

index = faiss.IndexFlatIP(emb.shape[1])     # exact search; fine for ~13k vectors
index.add(emb)
faiss.write_index(index, str(INDEX_DIR / f"faiss_{TAG}.index"))

print("Embeddings shape:", emb.shape)
print("Index size      :", index.ntotal)
print("Saved to        :", INDEX_DIR)