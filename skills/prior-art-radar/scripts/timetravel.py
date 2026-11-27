"""Time-travel test: would the radar have found the prior art you found by hand?

Set `timetravel` in config.json:
    "timetravel": {
        "start": "2024-01-01", "end": "2025-06-30",
        "ground_truth": ["arxiv:2405.01234", "pmid:38123456"]
    }
`ground_truth` = the papers you found manually that overlapped the method.

The script fetches everything your queries return in that window, adds the
ground-truth papers if the queries missed them (and reports that: a paper the
queries never surface can't be found, which is a finding in itself), ranks the
whole pool with keyword, semantic and hybrid retrieval, and prints where each
ground-truth paper lands.

With two ground-truth papers this is a case study, not a statistic: report
the ranks, not a percentage.

    python3 scripts/timetravel.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from radar import SKILL_DIR, load_config, rank_papers  # noqa: E402
from rag.embed import get_embedder  # noqa: E402
from paper_sources import dedupe, fetch_all, fetch_arxiv_ids, fetch_pubmed_ids, title_key  # noqa: E402


def fetch_ground_truth(ids):
    arxiv = [i.split(":", 1)[1] for i in ids if i.startswith("arxiv:")]
    pubmed = [i.split(":", 1)[1] for i in ids if i.startswith("pmid:")]
    return fetch_arxiv_ids(arxiv) + fetch_pubmed_ids(pubmed)


def merge_ground_truth(pool, gt_papers, gt_ids):
    """Add ground-truth papers to the pool, keeping their ids.

    A ground-truth paper counts as surfaced by the queries if the pool already
    had it under the same id, or the same paper from the other source (same
    title). Ground-truth copies go first so dedupe keeps *their* ids.
    Returns (pool, surfaced: {gt_id: bool})."""
    gt_titles = {p["id"]: title_key(p["title"]) for p in gt_papers}
    pool_ids, pool_titles = {p["id"] for p in pool}, {title_key(p["title"]) for p in pool}
    surfaced = {g: g in pool_ids or gt_titles.get(g) in pool_titles for g in gt_ids}
    return dedupe(gt_papers + pool), surfaced


def ranks_of(ranked, ids):
    position = {r["paper"]["id"]: i for i, r in enumerate(ranked, 1)}
    return {gid: position.get(gid) for gid in ids}


def main():
    config = load_config()
    tt = config.get("timetravel") or {}
    gt = tt.get("ground_truth") or []
    if not gt:
        raise SystemExit("Add timetravel.ground_truth (e.g. ['arxiv:2405.01234']) to config.json first.")

    pool, errors = fetch_all(config["queries"], tt["start"], tt["end"], tt.get("max_per_query", 200))
    pool, found_by_queries = merge_ground_truth(pool, fetch_ground_truth(gt), gt)
    present = {p["id"] for p in pool}

    try:
        embedder = get_embedder(config.get("embedder", "none"))
    except Exception as e:  # missing package, or the model download failed
        embedder, errors = None, errors + [f"semantic search off: {e}"]
    modes = ["keyword"] + (["semantic", "hybrid"] if embedder else [])

    claims = config["method"]["claims"]
    results = {m: ranks_of(rank_papers(pool, claims, embedder, mode=m), gt) for m in modes}

    print(f"Pool: {len(pool)} papers from {tt['start']} to {tt['end']}")
    print("Random ranking would put a paper at about", len(pool) // 2)
    header = "| Paper | Surfaced by queries | " + " | ".join(f"{m} rank" for m in modes) + " |"
    print("\n" + header + "\n|" + "---|" * (2 + len(modes)))
    for g in gt:
        cells = [str(results[m][g] or "not ranked") for m in modes]
        surfaced = "yes" if found_by_queries[g] else "no (added by id)"
        if g not in present:
            surfaced = "no, and fetch by id failed"
        print(f"| {g} | {surfaced} | " + " | ".join(cells) + " |")
    if errors:
        print("\n⚠ " + "; ".join(errors[:3]))

    out = SKILL_DIR / "data" / "timetravel.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"window": [tt["start"], tt["end"]], "pool_size": len(pool),
                               "surfaced_by_queries": found_by_queries, "ranks": results}, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
