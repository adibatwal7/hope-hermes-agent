import sqlite3
import tempfile
import unittest
from pathlib import Path

import _paths
from memory import (add_fact, all_facts, build_index, current_ids, import_notes,
                    open_store, parse_note, retrieve, today)
from memory_eval import EXAMPLES, load_jsonl, run

FACTS = [
    {"id": 1, "key": "job.acme", "date": "2026-10-05", "text": "Acme interview scheduled for the ML engineer role."},
    {"id": 2, "key": "job.acme", "date": "2026-11-20", "text": "Acme made an offer for the ML engineer role."},
    {"id": 3, "key": None, "date": "2026-10-01", "text": "Favourite study spot is the library."},
    {"id": 4, "key": "job.acme", "date": "2027-01-10", "text": "Started the job at Acme."},
]


class TimeLogicTests(unittest.TestCase):
    def test_newest_fact_per_key_wins(self):
        self.assertEqual(current_ids(FACTS, "2026-10-20"), {1, 3})
        self.assertEqual(current_ids(FACTS, "2026-12-01"), {2, 3})
        self.assertEqual(current_ids(FACTS, "2027-02-01"), {3, 4})
        self.assertEqual(current_ids(FACTS, "2026-09-01"), set())

    def test_time_aware_vs_naive(self):
        idx = build_index(FACTS)
        q = "Where do I stand with the Acme ML engineer role?"
        aware = retrieve(idx, FACTS, q, "2026-10-20", k=3, time_aware=True)
        naive = retrieve(idx, FACTS, q, "2026-10-20", k=3, time_aware=False)
        self.assertEqual([h.chunk["doc_id"] for h in aware], [1])
        self.assertTrue({2, 1} <= {h.chunk["doc_id"] for h in naive})  # naive sees the future too


class TodayTests(unittest.TestCase):
    def test_today_uses_the_configured_time_zone(self):
        import os
        from datetime import datetime
        from zoneinfo import ZoneInfo
        old = os.environ.get("HOPE_TZ")
        try:
            for tz in ("America/New_York", "Asia/Kolkata"):
                os.environ["HOPE_TZ"] = tz
                self.assertEqual(today(), datetime.now(ZoneInfo(tz)).date().isoformat())
        finally:
            if old is None:
                os.environ.pop("HOPE_TZ", None)
            else:
                os.environ["HOPE_TZ"] = old


class StoreTests(unittest.TestCase):
    def test_add_list_and_date_validation(self):
        with tempfile.TemporaryDirectory() as d:
            db = open_store(Path(d) / "m.db")
            add_fact(db, "Applied to Acme", "2026-11-01", key="job.acme")
            self.assertEqual(all_facts(db)[0]["key"], "job.acme")
            with self.assertRaises(ValueError):
                add_fact(db, "bad", "11/01/2026")
            db.close()

    def test_import_notes_is_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            notes = Path(d) / "notes"
            notes.mkdir()
            (notes / "2026-11-02 acme.md").write_text("---\nkey: job.acme\n---\nPhone screen passed.")
            (notes / "ideas.md").write_text("---\ndate: 2026-11-03\n---\n" + "word " * 300)
            (notes / "undated.md").write_text("No date here.")
            db = open_store(Path(d) / "m.db")
            added, skipped = import_notes(db, notes)
            self.assertEqual(added, 1 + 3)  # keyed note = 1 fact; 300-word note = 3 chunks
            self.assertEqual(skipped, ["undated.md"])
            self.assertEqual(import_notes(db, notes)[0], 0)
            db.close()

    def test_same_file_name_in_two_folders(self):
        with tempfile.TemporaryDirectory() as d:
            notes = Path(d) / "notes"
            for sub in ("work", "life"):
                (notes / sub).mkdir(parents=True)
                (notes / sub / "index.md").write_text(f"---\ndate: 2026-11-0{1 if sub == 'work' else 2}\n---\n{sub} note")
            db = open_store(Path(d) / "m.db")
            self.assertEqual(import_notes(db, notes)[0], 2)
            db.close()

    def test_parse_note_front_matter(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.md"
            p.write_text("---\ndate: '2026-11-05'\nkey: job.globex\n---\nOffer received.")
            self.assertEqual(parse_note(p), ("2026-11-05", "job.globex", "Offer received."))


class EvalTests(unittest.TestCase):
    def test_synthetic_eval_runs_and_time_aware_is_never_stale(self):
        r = run(load_jsonl(EXAMPLES / "facts.synthetic.jsonl"),
                load_jsonl(EXAMPLES / "questions.synthetic.jsonl"))
        self.assertEqual(r["time-aware"]["stale@1"], 0.0)
        self.assertGreater(r["naive RAG"]["stale@1"], 0.0)


if __name__ == "__main__":
    unittest.main()
