"""Keyword (BM25), semantic (embeddings) and hybrid (RRF) search over chunks.

Hybrid uses Reciprocal Rank Fusion: each chunk scores sum(1 / (k + rank))
over the keyword and semantic rankings, with k = 60. It needs no score
calibration between BM25 and cosine similarity, which is why it's robust.

Every search returns Hit objects: the chunk dict plus the scores that put
it there, so results stay explainable.
"""
from dataclasses import dataclass, field

from .bm25 import BM25
from .text import tokenize

MODES = ("keyword", "semantic", "hybrid")


@dataclass
class Hit:
    chunk: dict
    score: float
    rank: int
    detail: dict = field(default_factory=dict)  # e.g. {"bm25": 3.1, "cosine": 0.62}


def _top(scores, k):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order[:k]


def rrf(rankings, k=60):
    """Fuse ranked lists of ids. Returns [(id, fused_score)] best first."""
    fused = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


class Index:
    def __init__(self, chunks, embedder=None):
        self.chunks = list(chunks)
        self.embedder = embedder
        self.bm25 = BM25([tokenize(c["text"]) for c in self.chunks])
        self.vectors = None
        if embedder is not None and self.chunks:
            self.vectors = embedder.encode_docs([c["text"] for c in self.chunks])

    def __len__(self):
        return len(self.chunks)

    @property
    def can_semantic(self):
        return self.vectors is not None

    # -- raw scores -------------------------------------------------------
    def keyword_scores(self, query):
        return self.bm25.scores(tokenize(query))

    def semantic_scores(self, query):
        if not self.can_semantic:
            raise RuntimeError("No embedder configured; use mode='keyword'.")
        q = self.embedder.encode_queries([query])[0]
        return (self.vectors @ q).tolist()

    # -- searches ---------------------------------------------------------
    def search(self, query, k=5, mode="hybrid", depth=50, rrf_k=60, allowed=None):
        """Top-k Hits. `allowed`: optional predicate on the chunk dict
        (e.g. a date filter); disallowed chunks never appear."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not self.chunks:
            return []
        if mode == "hybrid" and not self.can_semantic:
            mode = "keyword"  # graceful fallback when no embedder is installed

        ok = [allowed is None or allowed(c) for c in self.chunks]
        kw = self.keyword_scores(query) if mode in ("keyword", "hybrid") else None
        sem = self.semantic_scores(query) if mode in ("semantic", "hybrid") else None

        def ranked(scores, positive_only):
            idx = [i for i in _top(scores, len(scores)) if ok[i]]
            if positive_only:  # BM25 = 0 means no query word matched at all
                idx = [i for i in idx if scores[i] > 0]
            return idx

        def detail(i):
            d = {}
            if kw is not None:
                d["bm25"] = round(kw[i], 4)
            if sem is not None:
                d["cosine"] = round(sem[i], 4)
            return d

        if mode == "keyword":
            order = ranked(kw, positive_only=True)[:k]
            return [Hit(self.chunks[i], kw[i], r, detail(i)) for r, i in enumerate(order, 1)]
        if mode == "semantic":
            order = ranked(sem, positive_only=False)[:k]
            return [Hit(self.chunks[i], sem[i], r, detail(i)) for r, i in enumerate(order, 1)]

        fused = rrf([ranked(kw, True)[:depth], ranked(sem, False)[:depth]], k=rrf_k)[:k]
        return [Hit(self.chunks[i], s, r, detail(i)) for r, (i, s) in enumerate(fused, 1)]


def best_per_doc(hits):
    """Keep each document's best-ranked hit, preserving order."""
    seen, out = set(), []
    for hit in hits:
        doc = hit.chunk.get("doc_id")
        if doc not in seen:
            seen.add(doc)
            out.append(hit)
    return out
