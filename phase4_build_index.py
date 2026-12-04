import numpy as np, faiss
from src.config import INDEX_DIR, EMBED_MODEL

tag = EMBED_MODEL.split("/")[-1]
emb = np.load(INDEX_DIR / f"emb_{tag}.npy").astype("float32")
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)
faiss.write_index(index, str(INDEX_DIR / f"faiss_{tag}.index"))
print("Embeddings:", emb.shape, "| Index size:", index.ntotal)