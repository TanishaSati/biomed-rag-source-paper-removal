import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, SEED
from src.utils import load_jsonl, save_jsonl

df = pd.DataFrame(load_jsonl(DATA_PROCESSED / "pubmedqa_all.jsonl"))

# stratified 100: keeps the ~55/34/11 label ratio
dev, _ = train_test_split(
    df, train_size=100, stratify=df["label"], random_state=SEED
)

save_jsonl(dev.to_dict("records"), DATA_PROCESSED / "pubmedqa_dev100.jsonl")
print(len(dev), "questions")
print(dev["label"].value_counts())