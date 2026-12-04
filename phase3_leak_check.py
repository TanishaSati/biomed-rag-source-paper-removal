from src.config import DATA_PROCESSED
from src.utils import load_jsonl

for r in load_jsonl(DATA_PROCESSED / "pubmedqa_all.jsonl"):
    if r["long_answer"][:80] in r["context"]:
        print("PMID    :", r["pubid"])
        print("Question:", r["question"])
        print("Label   :", r["label"])
        print("Conclusion:", r["long_answer"])
        print("Context end:", r["context"][-400:])