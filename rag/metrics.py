"""Ranking metrics shared by every evaluation in this repo.

`ranked` is a list of ids, best first. `relevant` is a set of ids, or a
dict id -> graded relevance (used by nDCG; other metrics treat > 0 as
relevant).
"""
import math


def _rel_set(relevant):
    if isinstance(relevant, dict):
        return {k for k, v in relevant.items() if v > 0}
    return set(relevant)


def precision_at_k(ranked, relevant, k):
    rel = _rel_set(relevant)
    return sum(1 for r in ranked[:k] if r in rel) / k if k else 0.0


def recall_at_k(ranked, relevant, k):
    rel = _rel_set(relevant)
    if not rel:
        return 0.0
    return len(rel.intersection(ranked[:k])) / len(rel)


def reciprocal_rank(ranked, relevant):
    rel = _rel_set(relevant)
    for i, r in enumerate(ranked, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0


def average_precision(ranked, relevant):
    rel = _rel_set(relevant)
    hits, total = 0, 0.0
    for i, r in enumerate(ranked, start=1):
        if r in rel:
            hits += 1
            total += hits / i
    return total / len(rel) if rel else 0.0


def ndcg_at_k(ranked, relevant, k):
    gains = relevant if isinstance(relevant, dict) else {r: 1 for r in relevant}
    dcg = sum(gains.get(r, 0) / math.log2(i + 1) for i, r in enumerate(ranked[:k], start=1))
    ideal = sorted((g for g in gains.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0
