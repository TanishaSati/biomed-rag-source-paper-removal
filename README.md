# Grounding Biomedical Answers in PubMed: How Much of RAG's Benefit Survives Without the Source Paper?

A controlled, low-resource study of Retrieval-Augmented Generation (RAG) on biomedical
question answering. We ask: **when the paper a question was written from is missing from the
retrieved context, how much of RAG's benefit remains?**

## Summary of findings (PubMedQA, 999 questions, Qwen2.5-7B-Instruct 4-bit)

| Setting | Accuracy |
|---|---|
| Majority class (always "yes") | 0.552 |
| No retrieval | 0.539 |
| RAG, top-5 | 0.702 |
| RAG, top-5, source paper removed | 0.445 |

- Without retrieval the model is statistically indistinguishable from always answering "yes".
- Standard RAG improves accuracy by about 16 points.
- Removing the source paper drops accuracy below the no-retrieval baseline (predictions shift toward "no").
- More retrieved chunks (k = 1, 3, 5, 10; 300-question subset) gave no benefit.
- Retrieval of the source paper (Recall@5): dense 0.978, hybrid 0.966, BM25 0.933.

These results hold for this benchmark, corpus and model only. The removal test uses on-topic
distractors by construction, so it is a stress test, not a typical real-world estimate.
Yes/no scoring cannot output "maybe", so the 110 "maybe" questions always count as errors.

## Pipeline

```
Question -> bge-small embedding -> FAISS top-10 chunks -> (optional: drop source-paper chunks)
         -> prompt (instruction + k chunks + question) -> Qwen2.5-7B-Instruct
         -> first-token scores for "yes" vs "no" -> prediction
```

- **Benchmark:** PubMedQA `pqa_labeled` (Hugging Face `qiaojin/PubMedQA`), 1,000 questions, 1 excluded by a leakage check.
- **Corpus:** 1,000 source abstracts + 11,249 PubMed distractors (topical and random), 13,223 chunks (<= 300 words, 50 overlap).
- **Retrieval:** BAAI/bge-small-en-v1.5 + FAISS (exact inner product); BM25 and Reciprocal Rank Fusion for comparison.
- **LLM:** Qwen2.5-7B-Instruct, 4-bit NF4, run on a free Colab T4 GPU. Same model, prompt style and scoring in every condition.

## Repository layout

```
src/                    config, helpers, dense retriever
phase2_benchmark.py     download and inspect PubMedQA
phase3_*.py             dev split, fetch distractors, build/chunk corpus, leakage check, exclusion
phase4_*.py             embeddings, FAISS index, retrieval test
phase6_retrieve.py      save top-10 chunks per question
phase7_compare.py       baseline vs RAG, bootstrap CIs, McNemar
phase8_retrieval_methods.py   dense vs BM25 vs hybrid
phase9_*.py             ablation analysis and flipped-case examples
plot_results.py         confusion-matrix plots
notebooks/              Colab code for LLM scoring (baseline, RAG, source-removed, k sweep)
results/                result files and figures
```

## Reproducing

1. **Setup** (Python 3.10+):
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure:** set your own email in `src/config.py` (`NCBI_EMAIL`), which NCBI requires for E-utilities.
3. **Data and corpus (laptop, CPU):**
   ```bash
   python phase2_benchmark.py
   python phase3_fetch.py
   python phase3_build_corpus.py
   python phase3_exclude.py
   ```
4. **Embeddings and index:** run `phase4_embed.py` locally, or embed on Colab and put the `.npy` file in `indexes/`, then `python phase4_build_index.py`.
5. **Retrieval:** `python phase4_retrieval_test.py`, `python phase6_retrieve.py`.
6. **LLM scoring (Colab, GPU):** run the notebooks in `notebooks/`, then download the result files into `results/`.
7. **Analysis:** `python phase7_compare.py`, `python phase8_retrieval_methods.py`, `python phase9_analysis.py`.

All runs use seed 42. Abstracts were fetched from PubMed in November 2026, so a re-fetch may
return slightly different distractors as PubMed changes.

## Data availability

- PubMedQA: https://huggingface.co/datasets/qiaojin/PubMedQA
- PubMed abstracts are not redistributed here. The corpus is rebuilt with `phase3_fetch.py` through the
  NCBI E-utilities API (https://www.ncbi.nlm.nih.gov/books/NBK25501/).

## Limitations

One LLM, one benchmark, one embedding model, a 12k-document corpus; PubMedQA questions derive
from paper titles, which inflates retrieval recall; the "shift toward no" explanation is a hypothesis;
the k-sweep uses 300 questions (intervals about +/-5 points).

## Citation

```
[Authors]. Grounding Biomedical Answers in PubMed: How Much of Retrieval-Augmented
Generation's Benefit Survives Without the Source Paper? [Conference], [Year].
```

## License

Code: MIT (see `LICENSE`). PubMedQA and PubMed content remain under their own terms.