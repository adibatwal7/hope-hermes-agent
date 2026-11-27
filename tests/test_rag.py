import unittest

import _paths  # noqa: F401
from rag.bm25 import BM25
from rag.chunk import chunk_document, chunk_text
from rag.embed import HashingEmbedder
from rag.index import Index, best_per_doc, rrf
from rag.metrics import (average_precision, ndcg_at_k, precision_at_k,
                         recall_at_k, reciprocal_rank)
from rag.text import split_sentences, stem, tokenize


def words(n):
    return " ".join(str(i) for i in range(n))


class ChunkTests(unittest.TestCase):
    def spans(self, n):
        return [(c.split()[0], c.split()[-1]) for c in chunk_text(words(n), 200, 40)]

    def test_no_words_lost_and_no_duplicate_tail(self):
        self.assertEqual(self.spans(500), [("0", "199"), ("160", "359"), ("320", "499")])
        self.assertEqual(self.spans(360), [("0", "199"), ("160", "359")])
        self.assertEqual(self.spans(201), [("0", "199"), ("160", "200")])
        self.assertEqual(len(self.spans(200)), 1)

    def test_edge_inputs(self):
        self.assertEqual(chunk_text("a b c"), ["a b c"])
        self.assertEqual(chunk_text(None), [])
        self.assertEqual(chunk_text(""), [])
        with self.assertRaises(ValueError):
            chunk_text("a b", size=10, overlap=10)

    def test_chunk_document_keeps_metadata(self):
        c = chunk_document({"id": "d1", "text": words(250), "date": "2026-11-01", "title": "T"})
        self.assertEqual([x["chunk_id"] for x in c], ["d1#0", "d1#1"])
        self.assertEqual(c[1]["date"], "2026-11-01")


class TextTests(unittest.TestCase):
    def test_stemming_joins_word_forms(self):
        self.assertEqual({stem(w) for w in ["training", "trained", "trains", "train"]}, {"train"})
        self.assertEqual({stem(w) for w in ["embeddings", "embedding", "embed", "embedded"]}, {"embed"})
        self.assertEqual({stem(w) for w in ["based", "base", "bases"]}, {"base"})
        self.assertEqual({stem(w) for w in ["release", "released", "releases"]}, {"releas"})
        self.assertEqual({stem(w) for w in ["settings", "setting", "set"]}, {"set"})
        self.assertEqual(stem("seeing"), "see")
        self.assertEqual(stem("running"), "run")
        self.assertEqual(stem("status"), "status")     # -us endings left alone
        self.assertEqual(stem("studies"), "study")

    def test_tokenize_drops_stopwords_and_punctuation(self):
        self.assertEqual(tokenize("The EEG-to-text model!"), ["eeg", "text", "model"])

    def test_sentences(self):
        self.assertEqual(len(split_sentences("One thing. Two things! Three?")), 3)


class BM25Tests(unittest.TestCase):
    def test_rare_term_outweighs_common_term(self):
        docs = [["cat", "dog"], ["cat", "fish"], ["cat", "bird"]]
        s = BM25(docs).scores(["cat", "fish"])
        self.assertEqual(max(range(3), key=lambda i: s[i]), 1)

    def test_no_match_scores_zero(self):
        self.assertEqual(BM25([["a"], ["b"]]).scores(["zzz"]), [0.0, 0.0])

    def test_empty_corpus(self):
        self.assertEqual(BM25([]).scores(["a"]), [])


class IndexTests(unittest.TestCase):
    def setUp(self):
        docs = [
            {"id": "a", "text": "We pretrain an EEG encoder with a contrastive objective."},
            {"id": "b", "text": "Sleep stages shift across the night in predictable cycles."},
            {"id": "c", "text": "Stripe escrow payouts and automated refunds for a marketplace."},
        ]
        self.chunks = [c for d in docs for c in chunk_document(d)]

    def test_keyword_finds_exact_terms(self):
        hits = Index(self.chunks).search("contrastive encoder", mode="keyword")
        self.assertEqual(hits[0].chunk["doc_id"], "a")
        self.assertEqual(len(hits), 1)  # docs with no matching word are not returned

    def test_hybrid_falls_back_to_keyword_without_embedder(self):
        hits = Index(self.chunks).search("refunds", mode="hybrid")
        self.assertEqual([h.chunk["doc_id"] for h in hits], ["c"])

    def test_semantic_and_hybrid_with_embedder(self):
        idx = Index(self.chunks, embedder=HashingEmbedder())
        self.assertTrue(idx.can_semantic)
        for mode in ("semantic", "hybrid"):
            top = idx.search("escrow payouts refunds", k=3, mode=mode)[0]
            self.assertEqual(top.chunk["doc_id"], "c", mode)
            self.assertIn("cosine", top.detail)

    def test_allowed_filter_hides_chunks(self):
        idx = Index(self.chunks, embedder=HashingEmbedder())
        hits = idx.search("refunds", mode="hybrid", allowed=lambda c: c["doc_id"] != "c")
        self.assertNotIn("c", [h.chunk["doc_id"] for h in hits])

    def test_semantic_without_embedder_raises(self):
        with self.assertRaises(RuntimeError):
            Index(self.chunks).search("x", mode="semantic")

    def test_rrf_rewards_agreement(self):
        fused = rrf([["x", "y", "z"], ["y", "x", "w"]])
        self.assertEqual({fused[0][0], fused[1][0]}, {"x", "y"})
        self.assertAlmostEqual(dict(fused)["x"], 1 / 61 + 1 / 62)

    def test_best_per_doc(self):
        class H:  # minimal stand-in for Hit
            def __init__(self, d):
                self.chunk = {"doc_id": d}
        self.assertEqual([h.chunk["doc_id"] for h in best_per_doc([H("a"), H("b"), H("a")])], ["a", "b"])


class MetricTests(unittest.TestCase):
    def test_hand_computed_values(self):
        ranked, rel = ["d1", "d2", "d3", "d4"], {"d1", "d3"}
        self.assertAlmostEqual(precision_at_k(ranked, rel, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, rel, 2), 0.5)
        self.assertAlmostEqual(reciprocal_rank(["x", "d3"], rel), 0.5)
        self.assertAlmostEqual(average_precision(ranked, rel), (1 / 1 + 2 / 3) / 2)
        self.assertAlmostEqual(ndcg_at_k(["d1", "d3"], rel, 2), 1.0)
        self.assertAlmostEqual(ndcg_at_k(["x", "d1"], {"d1"}, 2), 1 / 1.5849625007, places=6)


if __name__ == "__main__":
    unittest.main()
