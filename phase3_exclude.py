import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, SEED
from src.utils import load_jsonl, save_jsonl

EXCLUDE = {"24519615"}   # conclusion sentence duplicated in context

df = pd.DataFrame(load_jsonl(DATA_PROCESSED / "pubmedqa_all.jsonl"))
df = df[~df["pubid"].isin(EXCLUDE)].reset_index(drop=True)
save_jsonl(df.to_dict("records"), DATA_PROCESSED / "pubmedqa_eval.jsonl")
print("Eval set:", len(df))
print(df["label"].value_counts())

# rebuild the stratified dev subset from the cleaned set
dev, _ = train_test_split(df, train_size=100, stratify=df["label"], random_state=SEED)
save_jsonl(dev.to_dict("records"), DATA_PROCESSED / "pubmedqa_dev100.jsonl")
print("\nDev100:", len(dev))
print(dev["label"].value_counts())