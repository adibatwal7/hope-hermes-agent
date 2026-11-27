import unittest

import _paths  # noqa: F401
from paper_sources import dedupe, parse_arxiv, parse_pubmed
from radar import highlight, rank_papers
from timetravel import merge_ground_truth
from rag.embed import HashingEmbedder

ARXIV = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2405.01234v2</id>
    <published>2024-05-02T17:00:00Z</published>
    <title>Contrastive Pretraining
      for EEG Sleep Staging</title>
    <summary>We pretrain an EEG encoder with a contrastive loss. Results improve sleep staging.</summary>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format</id>
    <title>Error</title>
  </entry>
</feed>"""

PUBMED = b"""<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">38123456</PMID>
      <Article>
        <Journal><JournalIssue><PubDate><Year>2024</Year><Month>Mar</Month></PubDate></JournalIssue></Journal>
        <ArticleTitle>Self-supervised <i>EEG</i> features for seizure detection</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Labelled EEG is scarce.</AbstractText>
          <AbstractText Label="METHODS">A masked autoencoder learns EEG features.</AbstractText>
        </Abstract>
        <AuthorList><Author><LastName>Doe</LastName><ForeName>Jane</ForeName></Author></AuthorList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>"""


def paper(pid, title, abstract):
    return {"id": pid, "source": "test", "title": title, "abstract": abstract,
            "date": "2024-01-01", "url": "u", "authors": []}


class ParseTests(unittest.TestCase):
    def test_arxiv(self):
        papers = parse_arxiv(ARXIV)
        self.assertEqual(len(papers), 1)  # the error entry is skipped
        p = papers[0]
        self.assertEqual(p["id"], "arxiv:2405.01234")  # version suffix removed
        self.assertEqual(p["date"], "2024-05-02")
        self.assertEqual(p["title"], "Contrastive Pretraining for EEG Sleep Staging")
        self.assertEqual(p["authors"], ["Ada Lovelace", "Alan Turing"])

    def test_pubmed(self):
        p = parse_pubmed(PUBMED)[0]
        self.assertEqual(p["id"], "pmid:38123456")
        self.assertEqual(p["title"], "Self-supervised EEG features for seizure detection")  # inline tags kept as text
        self.assertEqual(p["date"], "2024-03-01")
        self.assertIn("METHODS: A masked autoencoder", p["abstract"])
        self.assertEqual(p["authors"], ["Jane Doe"])

    def test_dedupe_by_title_across_sources(self):
        a = paper("arxiv:1", "Contrastive EEG Pretraining!", "x")
        b = paper("pmid:2", "contrastive eeg pretraining", "y")
        self.assertEqual(len(dedupe([a, b, a])), 1)


class TimeTravelTests(unittest.TestCase):
    def test_ground_truth_keeps_its_id_when_other_source_has_it(self):
        pool = [paper("arxiv:9", "Contrastive EEG Pretraining", "x"), paper("arxiv:8", "Other", "y")]
        gt_papers = [paper("pmid:1", "Contrastive EEG pretraining", "x")]
        merged, surfaced = merge_ground_truth(pool, gt_papers, ["pmid:1"])
        ids = {p["id"] for p in merged}
        self.assertIn("pmid:1", ids)          # the ground-truth id survives dedupe
        self.assertNotIn("arxiv:9", ids)      # its duplicate from the other source is dropped
        self.assertTrue(surfaced["pmid:1"])   # the queries did find the paper

    def test_missing_ground_truth_is_reported(self):
        merged, surfaced = merge_ground_truth([paper("arxiv:8", "Other", "y")],
                                              [paper("pmid:1", "New paper", "z")], ["pmid:1"])
        self.assertFalse(surfaced["pmid:1"])
        self.assertEqual(len(merged), 2)


class RankTests(unittest.TestCase):
    def setUp(self):
        self.claims = ["Contrastive pretraining learns EEG representations without labels.",
                       "Channel dropout augmentation improves sleep staging transfer."]
        self.papers = [
            paper("p1", "Stock prices", "We forecast equity returns with gradient boosting."),
            paper("p2", "Contrastive EEG", "Contrastive pretraining learns EEG representations from unlabelled recordings."),
            paper("p3", "Sleep staging transfer", "Channel dropout augmentation improves sleep staging transfer. Also contrastive pretraining of EEG."),
        ]

    def test_keyword_ranking(self):
        ranked = rank_papers(self.papers, self.claims, mode="keyword")
        ids = [r["paper"]["id"] for r in ranked]
        self.assertNotIn("p1", ids)               # no shared words -> not ranked
        self.assertEqual(set(ids), {"p2", "p3"})  # both relevant papers, each tops one claim
        self.assertEqual({r["claim"] for r in ranked}, {0, 1})

    def test_hybrid_ranking_and_highlight(self):
        emb = HashingEmbedder()
        ranked = rank_papers(self.papers, self.claims, embedder=emb)
        self.assertEqual(ranked[-1]["paper"]["id"], "p1")  # unrelated paper last
        self.assertIsNotNone(ranked[0]["cosine"])
        sent = highlight(self.papers[2], self.claims[1], emb)
        self.assertIn("Channel dropout", sent)

    def test_empty_inputs(self):
        self.assertEqual(rank_papers([], self.claims), [])
        self.assertEqual(rank_papers(self.papers, []), [])


if __name__ == "__main__":
    unittest.main()
