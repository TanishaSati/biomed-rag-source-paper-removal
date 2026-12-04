import json
def load(p): return {r["pubid"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
k5 = load("results/rag/full_rag_k5_C2.jsonl")
nog = load("results/ablations/full_rag_k5_nogold_C2.jsonl")
q = {r["pubid"]: r["question"] for r in map(json.loads, open("data/processed/pubmedqa_eval.jsonl", encoding="utf-8"))}
flip = [i for i in k5 if k5[i]["pred"] == k5[i]["label"] and nog[i]["pred"] != nog[i]["label"]]
print("Right with gold paper, wrong without:", len(flip))
for i in flip[:6]:
    print(f"\nPMID {i} | true={k5[i]['label']} | with gold={k5[i]['pred']} | gold removed={nog[i]['pred']}")
    print("Q:", q[i])