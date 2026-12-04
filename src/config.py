from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_CORPUS = ROOT / "data" / "corpus"
INDEX_DIR = ROOT / "indexes"
RESULTS_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"

# ---------- Reproducibility ----------
SEED = 42

# ---------- Benchmark ----------
BENCHMARK_NAME = "qiaojin/PubMedQA"
BENCHMARK_CONFIG = "pqa_labeled"      # 1,000 expert-labeled questions

# ---------- PubMed corpus (Phase 3) ----------
NCBI_EMAIL = "your_email@example.com"   
NCBI_API_KEY = None                     # optional, gives faster downloads
CORPUS_SIZE = 50_000                    # start small

# ---------- Chunking (Phase 3) ----------
CHUNK_SIZE = 300        # words per chunk
CHUNK_OVERLAP = 50

# ---------- Embedding (Phase 4) ----------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small and fast; we'll compare with a biomedical model later

# ---------- Retrieval ----------
TOP_K = 5