import json
from collections import Counter

import pandas as pd
from datasets import load_dataset

from src.config import BENCHMARK_NAME, BENCHMARK_CONFIG, DATA_RAW, DATA_PROCESSED, SEED
from src.utils import save_jsonl, set_seed

set_seed(SEED)
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

# ---------- 1. Download ----------
print("Downloading PubMedQA (pqa_labeled)...")
ds = load_dataset(BENCHMARK_NAME, BENCHMARK_CONFIG, split="train")
print(ds)

# ---------- 2. Convert to clean records ----------
records = []
for row in ds:
    records.append({
        "pubid": str(row["pubid"]),
        "question": row["question"].strip(),
        "context": " ".join(row["context"]["contexts"]).strip(),
        "long_answer": row["long_answer"].strip(),
        "label": row["final_decision"].strip().lower(),
    })

save_jsonl(records, DATA_PROCESSED / "pubmedqa_all.jsonl")
print(f"\nSaved {len(records)} questions -> data/processed/pubmedqa_all.jsonl")

# ---------- 3. Fixed dev subset (for fast experiments) ----------
df = pd.DataFrame(records)
dev = df.sample(n=100, random_state=SEED)
save_jsonl(dev.to_dict("records"), DATA_PROCESSED / "pubmedqa_dev100.jsonl")
print("Saved 100-question dev subset -> data/processed/pubmedqa_dev100.jsonl")

# ---------- 4. Inspect ----------
print("\n===== LABEL DISTRIBUTION (all 1000) =====")
print(df["label"].value_counts())
print((df["label"].value_counts(normalize=True) * 100).round(1).astype(str) + "%")

print("\n===== LABEL DISTRIBUTION (dev100) =====")
print(dev["label"].value_counts())

df["q_words"] = df["question"].str.split().str.len()
df["ctx_words"] = df["context"].str.split().str.len()
print("\n===== LENGTH STATS (words) =====")
print(df[["q_words", "ctx_words"]].describe().round(1))

print("\n===== UNIQUE PMIDs =====")
print("unique pubids:", df["pubid"].nunique(), "of", len(df))

print("\n===== 2 SAMPLE ITEMS =====")
for r in records[:2]:
    print("PMID    :", r["pubid"])
    print("Question:", r["question"])
    print("Label   :", r["label"])
    print("Context :", r["context"][:400], "...")
    print("Concl.  :", r["long_answer"][:300])
    print("-" * 60)

# ---------- 5. Majority-class baseline ----------
majority = df["label"].value_counts(normalize=True).iloc[0]
print(f"\nMajority-class baseline accuracy: {majority:.3f}")
print("(Any model must beat this to be doing something useful.)")