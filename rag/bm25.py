"""Okapi BM25 in plain Python, so keyword search runs with no dependencies.

score(q, d) = sum over query terms t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
with idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)), which is never negative.
"""
import math
from collections import Counter


class BM25:
    def __init__(self, corpus_tokens, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs = [Counter(tokens) for tokens in corpus_tokens]
        self.doc_lens = [len(tokens) for tokens in corpus_tokens]
        self.n_docs = len(corpus_tokens)
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 0.0
        df = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        self.idf = {
            term: math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))
            for term, n in df.items()
        }

    def scores(self, query_tokens):
        """One score per document, in corpus order."""
        out = [0.0] * self.n_docs
        if not self.n_docs or not self.avgdl:
            return out
        terms = [t for t in set(query_tokens) if t in self.idf]
        for i, freqs in enumerate(self.doc_freqs):
            norm = self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avgdl)
            total = 0.0
            for term in terms:
                tf = freqs.get(term, 0)
                if tf:
                    total += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            out[i] = total
        return out
