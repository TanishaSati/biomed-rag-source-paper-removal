import json
import random
import re
import time
import xml.etree.ElementTree as ET

from Bio import Entrez
from tqdm import tqdm

from src.config import NCBI_EMAIL, NCBI_API_KEY, DATA_RAW, DATA_PROCESSED, SEED
from src.utils import load_jsonl

Entrez.email = NCBI_EMAIL
if NCBI_API_KEY:
    Entrez.api_key = NCBI_API_KEY
DELAY = 0.12 if NCBI_API_KEY else 0.4      # NCBI limit: 3 req/s (10 with key)

# ---------- settings (scale these up later) ----------
N_TOPICAL_PER_Q = 10          # related papers per question  -> ~10,000
YEARS = list(range(2005, 2021))
N_RANDOM_PER_YEAR = 600       # -> ~9,600
BATCH = 200

random.seed(SEED)
DATA_RAW.mkdir(parents=True, exist_ok=True)
PMID_FILE = DATA_RAW / "distractor_pmids.json"
ABS_FILE = DATA_RAW / "pubmed_distractors.jsonl"


def with_retry(fn, tries=5):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            wait = 2 ** i
            print(f"  retry {i+1}/{tries} after error: {e} (sleep {wait}s)")
            time.sleep(wait)
    return None


def esearch(term, retmax, retstart=0):
    def _do():
        h = Entrez.esearch(db="pubmed", term=term, retmax=retmax, retstart=retstart)
        r = Entrez.read(h)
        h.close()
        return r["IdList"]
    res = with_retry(_do)
    time.sleep(DELAY)
    return res or []


# ---------- 1. collect candidate PMIDs ----------
source = load_jsonl(DATA_PROCESSED / "pubmedqa_all.jsonl")
source_pmids = {r["pubid"] for r in source}

if PMID_FILE.exists():
    cand = set(json.load(open(PMID_FILE)))
    print("Loaded", len(cand), "saved candidate PMIDs")
else:
    cand = set()
    print("Topical search (question text)...")
    for r in tqdm(source):
        q = re.sub(r"[^\w\s-]", " ", r["question"])
        cand.update(esearch(f"({q}) AND hasabstract", N_TOPICAL_PER_Q))

    print("Random-year search...")
    for y in tqdm(YEARS):
        start = random.randint(0, 5000)
        cand.update(esearch(f"hasabstract AND {y}[dp] AND English[lang]",
                            N_RANDOM_PER_YEAR, retstart=start))

    cand = sorted(cand - source_pmids)           # never include source papers twice
    json.dump(cand, open(PMID_FILE, "w"))
    print("Saved", len(cand), "candidate PMIDs")

cand = sorted(set(cand) - source_pmids)

# ---------- 2. fetch abstracts (resumable) ----------
done = set()
if ABS_FILE.exists():
    done = {json.loads(l)["pmid"] for l in open(ABS_FILE, encoding="utf-8")}
todo = [p for p in cand if p not in done]
print(f"{len(done)} already fetched, {len(todo)} to go")


def parse(xml_bytes):
    root = ET.fromstring(xml_bytes)
    out = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        t = art.find(".//ArticleTitle")
        title = "".join(t.itertext()).strip() if t is not None else ""
        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = (ab.get("Label") or "").upper()
            if label in ("CONCLUSION", "CONCLUSIONS"):   # keep corpus consistent
                continue
            txt = "".join(ab.itertext()).strip()
            if txt:
                parts.append(txt)
        abstract = " ".join(parts)
        year = art.findtext(".//PubDate/Year") or ""
        if pmid and len(abstract.split()) >= 50:
            out.append({"pmid": pmid, "title": title, "text": abstract, "year": year})
    return out


with open(ABS_FILE, "a", encoding="utf-8") as f:
    for i in tqdm(range(0, len(todo), BATCH)):
        batch = todo[i:i + BATCH]

        def _do():
            h = Entrez.efetch(db="pubmed", id=",".join(batch),
                              rettype="abstract", retmode="xml")
            data = h.read()
            h.close()
            return data

        data = with_retry(_do)
        time.sleep(DELAY)
        if data is None:
            continue
        for rec in parse(data):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()

print("Done ->", ABS_FILE)