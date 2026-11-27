"""Benchmark keyword vs semantic vs hybrid retrieval on BEIR SciFact.

SciFact (Wadden et al., 2020) pairs 300 test claims with the scientific
abstracts that support or refute them: 5,183 abstracts, expert judgments.
It's a close match for the Prior-Art Radar's job (find the abstract that
backs a technical claim), and it's a standard BEIR benchmark, so the
numbers are comparable with published ones.

Usage (from the repo root, needs internet the first time):
    python -m rag.benchmark                       # MiniLM, all 300 queries
    python -m rag.benchmark --embedder BAAI/bge-small-en-v1.5
    python -m rag.benchmark --embedder none       # keyword only

Writes docs/rag_benchmark.json and prints a table to paste into
docs/results.md.
"""
import argparse
import csv
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

from .embed import DEFAULT_MODEL, get_embedder
from .index import Index
from .metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "rag" / "data"
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def download_scifact():
    target = CACHE / "scifact"
    if (target / "corpus.jsonl").exists():
        return target
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SciFact from {URL} ...")
    req = urllib.request.Request(URL, headers={"User-Agent": "hope-rag-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(CACHE)
    return target


def load_scifact(path):
    corpus = []
    with open(path / "corpus.jsonl") as f:
        for line in f:
            d = json.loads(line)
            text = f"{d.get('title', '')}. {d.get('text', '')}".strip()
            corpus.append({"chunk_id": d["_id"], "doc_id": d["_id"], "text": text})
    queries = {}
    with open(path / "queries.jsonl") as f:
        for line in f:
            q = json.loads(line)
            queries[q["_id"]] = q["text"]
    qrels = {}
    with open(path / "qrels" / "test.tsv") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            if int(score) > 0:
                qrels.setdefault(qid, {})[did] = int(score)
    return corpus, {q: queries[q] for q in qrels}, qrels


def evaluate(index, queries, qrels, mode, k=10):
    ndcg, recall, mrr = [], [], []
    started = time.perf_counter()
    for qid, text in queries.items():
        ranked = [h.chunk["doc_id"] for h in index.search(text, k=k, mode=mode, depth=100)]
        ndcg.append(ndcg_at_k(ranked, qrels[qid], k))
        recall.append(recall_at_k(ranked, qrels[qid], k))
        mrr.append(reciprocal_rank(ranked, qrels[qid]))
    ms = 1000 * (time.perf_counter() - started) / max(len(queries), 1)
    return {"ndcg@10": mean(ndcg), "recall@10": mean(recall), "mrr@10": mean(mrr), "ms_per_query": ms}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--embedder", default=DEFAULT_MODEL, help="model name, or 'none'")
    ap.add_argument("--limit", type=int, default=0, help="only the first N queries (quick check)")
    args = ap.parse_args(argv)

    corpus, queries, qrels = load_scifact(download_scifact())
    if args.limit:
        queries = dict(list(queries.items())[: args.limit])
    print(f"SciFact: {len(corpus)} abstracts, {len(queries)} test queries")

    embedder = get_embedder(args.embedder)
    t0 = time.perf_counter()
    index = Index(corpus, embedder=embedder)
    print(f"Indexed in {time.perf_counter() - t0:.0f}s")

    modes = ["keyword"] + (["semantic", "hybrid"] if index.can_semantic else [])
    results = {m: evaluate(index, queries, qrels, m) for m in modes}

    print(f"\n| Mode | nDCG@10 | Recall@10 | MRR@10 | ms/query |\n|---|---|---|---|---|")
    for m, r in results.items():
        print(f"| {m} | {r['ndcg@10']:.3f} | {r['recall@10']:.3f} | {r['mrr@10']:.3f} | {r['ms_per_query']:.0f} |")

    out = ROOT / "docs" / "rag_benchmark.json"
    out.write_text(json.dumps({
        "dataset": "BEIR/scifact test", "n_queries": len(queries), "n_docs": len(corpus),
        "embedder": args.embedder, "results": results,
    }, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
