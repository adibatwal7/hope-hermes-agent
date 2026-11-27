import json
import unittest

import _paths
from discover import collapse_duplicates
from evaluate import average_precision, precision_at_k, recall_at_k, title_only
from rank import has, normalize, rank, score_job

CONFIG = json.loads((_paths.ROOT / "skills" / "job-discovery" / "config.example.json").read_text())
PROFILE, WEIGHTS = CONFIG["profile"], CONFIG["weights"]


def job(title, location="New York, NY", desc="", company="acme", label=None):
    j = {"id": f"{company}:{title}:{location}", "title": title, "company": company,
         "location": location, "url": "u", "description": desc}
    if label is not None:
        j["label"] = label
    return j


class NormalizeTests(unittest.TestCase):
    def test_whole_words_only(self):
        self.assertTrue(has(normalize("Retrieval (RAG) systems"), "rag"))
        self.assertFalse(has(normalize("storage systems"), "rag"))

    def test_plus_is_kept_so_staff_plus_needs_its_own_term(self):
        self.assertFalse(has(normalize("Staff+ Software Engineer"), "staff"))
        self.assertTrue(has(normalize("Staff+ Software Engineer"), "staff+"))
        self.assertTrue(has(normalize("C++ developer"), "c++"))


class FilterTests(unittest.TestCase):
    def excluded(self, location):
        return score_job(job("Machine Learning Engineer", location), PROFILE, WEIGHTS)[2] is not None

    def test_location_eligibility(self):
        for loc in ["Zurich, CH", "Brazil", "Remote - Brazil", "Remote, UK", "Toronto, Canada"]:
            self.assertTrue(self.excluded(loc), loc)
        for loc in ["Remote - US", "Remote", "London | New York", "In-Office", "", None]:
            self.assertFalse(self.excluded(loc), loc)

    def test_senior_titles_excluded(self):
        for title in ["Senior ML Engineer", "Sr. Data Scientist", "Staff Engineer", "ML Engineer III"]:
            self.assertIsNotNone(score_job(job(title), PROFILE, WEIGHTS)[2], title)

    def test_every_point_has_a_reason(self):
        score, reasons, why = score_job(job("Machine Learning Engineer, New Grad",
                                            desc="python pytorch sql"), PROFILE, WEIGHTS)
        self.assertIsNone(why)
        self.assertGreater(score, 0)
        self.assertTrue(any("title matches" in r for r in reasons))

    def test_rank_sorts_best_first(self):
        kept, _ = rank([job("Account Executive"), job("Machine Learning Engineer", desc="python pytorch")],
                       PROFILE, WEIGHTS)
        self.assertEqual(kept[0][0]["title"], "Machine Learning Engineer")


class CollapseTests(unittest.TestCase):
    def test_same_role_in_several_cities_becomes_one(self):
        out = collapse_duplicates([
            (job("Solutions Engineer", "New York", company="databricks"), 7.0, ["a"]),
            (job("Solutions Engineer", "Chicago", company="databricks"), 6.2, ["b"]),
            (job("Solutions Engineer", "New York", company="databricks"), 6.0, ["c"]),
        ])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][0]["location"], "New York · Chicago")
        self.assertEqual(out[0][1], 7.0)


class EvalMetricTests(unittest.TestCase):
    def test_hand_checked_ap(self):
        order = [{"label": 1}, {"label": 0}, {"label": 1}, {"label": 0}]
        self.assertAlmostEqual(precision_at_k(order, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(order, 2), 0.5)
        self.assertAlmostEqual(average_precision(order), (1 / 1 + 2 / 3) / 2)

    def test_title_only_baseline_zeroes_other_signals(self):
        w = title_only(WEIGHTS)
        self.assertEqual((w["skill"], w["entry_level"], w["location"], w["remote"]), (0, 0, 0, 0))
        self.assertEqual(w["title"], WEIGHTS["title"])
        self.assertNotEqual(WEIGHTS["skill"], 0)  # the original isn't mutated


if __name__ == "__main__":
    unittest.main()
