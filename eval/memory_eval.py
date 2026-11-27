"""Evaluate time-aware memory against naive RAG on dated questions.

Each question has an `as_of` date and the one fact that answers it *as of
that date*. Naive RAG searches every fact regardless of date; time-aware
retrieval only sees facts that were current then.

Metrics (per system):
- accuracy@1: the top fact is the expected one
- recall@3:   the expected fact is in the top 3
- stale@1:    the top fact is about the same thing (same key) but from the
              wrong time: outdated, or not yet true on that date. This is the
              failure mode that matters for personal memory.

    python3 eval/memory_eval.py                              # synthetic demo set
    python3 eval/memory_eval.py --facts eval/data/memory_facts.jsonl \
        --questions eval/data/memory_questions.jsonl         # your real set (private)
    python3 eval/memory_eval.py --embedder sentence-transformers/all-MiniLM-L6-v2

The synthetic set is a fictional person ("Sam") and only checks that the
pipeline works. Report numbers from your own labelled set, not this one.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "skills" / "memory" / "scripts"))

from memory import build_index, retrieve  # noqa: E402
from rag.embed import get_embedder  # noqa: E402
from rag.metrics import mean  # noqa: E402

EXAMPLES = ROOT / "skills" / "memory" / "examples"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run(facts_rows, questions, embedder=None, k=3):
    ref_to_id = {row["ref"]: i for i, row in enumerate(facts_rows, 1)}
    facts = [{"id": ref_to_id[r["ref"]], "key": r.get("key"), "text": r["text"],
              "date": r["date"]} for r in facts_rows]
    key_of = {f["id"]: f["key"] for f in facts}
    index = build_index(facts, embedder)

    results = {}
    for name, aware in (("naive RAG", False), ("time-aware", True)):
        acc, rec, stale, misses = [], [], [], []
        for q in questions:
            expected = ref_to_id[q["expected"]]
            hits = retrieve(index, facts, q["question"], q["as_of"], k=k, time_aware=aware)
            ids = [h.chunk["doc_id"] for h in hits]
            top = ids[0] if ids else None
            acc.append(top == expected)
            rec.append(expected in ids)
            wrong_time = top is not None and top != expected and key_of[top] and key_of[top] == key_of[expected]
            stale.append(bool(wrong_time))
            if top != expected:
                misses.append((q["question"], q["as_of"], top))
        results[name] = {"accuracy@1": mean(acc), "recall@3": mean(rec),
                         "stale@1": mean(stale), "misses": misses}
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="Time-aware memory vs naive RAG.")
    ap.add_argument("--facts", default=str(EXAMPLES / "facts.synthetic.jsonl"))
    ap.add_argument("--questions", default=str(EXAMPLES / "questions.synthetic.jsonl"))
    ap.add_argument("--embedder", default="none")
    ap.add_argument("--show-misses", action="store_true")
    args = ap.parse_args(argv)

    facts, questions = load_jsonl(args.facts), load_jsonl(args.questions)
    results = run(facts, questions, get_embedder(args.embedder))
    synthetic = "synthetic" in Path(args.facts).name
    print(f"{len(questions)} questions over {len(facts)} facts"
          f"{' (SYNTHETIC demo set: a pipeline check, not a result)' if synthetic else ''}\n")
    print("| System | Accuracy@1 | Recall@3 | Stale@1 |\n|---|---|---|---|")
    for name, r in results.items():
        print(f"| {name} | {r['accuracy@1']:.2f} | {r['recall@3']:.2f} | {r['stale@1']:.2f} |")
    if args.show_misses:
        for name, r in results.items():
            for question, as_of, top in r["misses"]:
                print(f"  {name} miss: {question!r} as of {as_of} -> fact id {top}")


if __name__ == "__main__":
    main()
