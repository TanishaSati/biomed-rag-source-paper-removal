import sys
import importlib

print("Python:", sys.version.split()[0])

packages = [
    "numpy", "pandas", "tqdm", "sklearn", "datasets", "Bio",
    "sentence_transformers", "faiss", "rank_bm25",
    "transformers", "torch",
]
for p in packages:
    try:
        m = importlib.import_module(p)
        print(f"[OK]   {p:22s} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"[FAIL] {p:22s} {e}")

import torch
print("\nCUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))

from src.config import ROOT, SEED
from src.utils import set_seed
set_seed(SEED)
print("\nProject root:", ROOT)
print("Setup complete.")