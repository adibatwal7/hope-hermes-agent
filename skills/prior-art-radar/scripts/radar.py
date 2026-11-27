"""Prior-Art Radar: weekly scan for new papers that overlap your method.

fetch (arXiv + PubMed, last N days) -> skip papers already reported -> rank
every paper against each claim of your method with hybrid retrieval -> report
the closest few, each with the claim it matches and the abstract sentence that
matches it. Only reported papers are remembered, so a relevant paper that
ranked just below the cut can still show up next week.

Run from the skill folder:
    python3 scripts/radar.py --dry-run          # preview, nothing saved
    python3 scripts/radar.py                    # report + remember what was shown
    python3 scripts/radar.py --since 2025-01-01 --until 2025-03-31 --dry-run

"Closest" is not "overlapping": the report shows similarity, and the person
reads the paper and decides.
"""
import argparse
import json
import os
import sqlite3
import sys
import textwrap
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _add_repo_to_path():
    """The shared rag/ package lives at the repo root. Find it whether this
    runs from the repo or from a copy in Hermes's skills folder."""
    candidates = [SKILL_DIR.parent.parent, os.environ.get("HOPE_REPO"),
                  "/opt/data/repos/hope-hermes-agent"]
    for c in candidates:
        if c and (Path(c) / "rag" / "index.py").exists():
            sys.path.insert(0, str(c))
            return
    raise SystemExit("Can't find the rag/ package. Set HOPE_REPO to the repo folder.")


_add_repo_to_path()

from rag.chunk import chunk_document  # noqa: E402
from rag.embed import get_embedder  # noqa: E402
from rag.index import Index, rrf  # noqa: E402
from rag.text import split_sentences, tokenize  # noqa: E402
from paper_sources import fetch_all  # noqa: E402


def paper_text(p):
    return f"{p['title']}. {p['abstract']}"


def highlight(paper, claim, embedder):
    """The abstract sentence closest to the claim (keyword fallback)."""
    sentences = split_sentences(paper["abstract"]) or [paper["title"]]
    idx = Index([{"chunk_id": i, "doc_id": i, "text": s} for i, s in enumerate(sentences)],
                embedder=embedder)
    hits = idx.search(claim, k=1, mode="hybrid")
    return hits[0].chunk["text"] if hits else sentences[0]


def rank_papers(papers, claims, embedder=None, mode="hybrid", depth=200):
    """Rank papers by overlap with the method's claims.

    For each claim, rank all papers (best chunk per paper). A paper's score
    is the RRF fusion of its ranks across claims, so a paper that matches
    several claims beats one that matches a single claim weakly.
    Each paper is reported against the claim it is most similar to.
    Returns [{"paper", "score", "claim", "claim_rank", "similarity", "cosine", "bm25"}].
    """
    if not papers or not claims:
        return []
    chunks = [c for p in papers for c in chunk_document(
        {"id": p["id"], "title": p["title"], "text": paper_text(p)}, size=150, overlap=30)]
    index = Index(chunks, embedder=embedder)
    if mode != "keyword" and not index.can_semantic:
        mode = "keyword"

    per_claim = []  # list of {paper_id: (rank, detail)}
    for claim in claims:
        seen, ranking = {}, []
        for hit in index.search(claim, k=len(chunks), mode=mode, depth=depth):
            pid = hit.chunk["doc_id"]
            if pid not in seen:
                seen[pid] = (len(seen) + 1, hit.detail)
                ranking.append(pid)
        per_claim.append((ranking, seen))

    fused = rrf([ranking for ranking, _ in per_claim])
    by_id = {p["id"]: p for p in papers}
    claim_tokens = [set(tokenize(c)) for c in claims]
    out = []
    for pid, score in fused:
        paper_tokens = set(tokenize(paper_text(by_id[pid])))

        def similarity(i):
            """Comparable across claims: cosine if we have embeddings, else the
            share of the claim's words that appear in the paper."""
            detail = per_claim[i][1][pid][1]
            if detail.get("cosine") is not None:
                return detail["cosine"]
            return len(claim_tokens[i] & paper_tokens) / max(len(claim_tokens[i]), 1)

        present = [i for i in range(len(claims)) if pid in per_claim[i][1]]
        best = max(present, key=lambda i: (similarity(i), -per_claim[i][1][pid][0]))
        rank_in_claim, detail = per_claim[best][1][pid]
        out.append({"paper": by_id[pid], "score": score, "claim": best,
                    "claim_rank": rank_in_claim, "similarity": round(similarity(best), 3),
                    "cosine": detail.get("cosine"), "bm25": detail.get("bm25")})
    return out


def open_db(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS seen (
        id TEXT PRIMARY KEY, first_seen TEXT, title TEXT, url TEXT)""")
    db.commit()
    return db


def load_config():
    path = SKILL_DIR / "config.json"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Copy config.example.json to config.json and edit it.")
    return json.loads(path.read_text())


def main(argv=None):
    ap = argparse.ArgumentParser(description="Weekly prior-art scan.")
    ap.add_argument("--dry-run", action="store_true", help="don't mark papers as seen")
    ap.add_argument("--top", type=int, help="how many papers to report")
    ap.add_argument("--since", help="YYYY-MM-DD (default: today - lookback_days)")
    ap.add_argument("--until", help="YYYY-MM-DD (default: today)")
    ap.add_argument("--mode", choices=["hybrid", "keyword", "semantic"], default="hybrid")
    args = ap.parse_args(argv)

    config = load_config()
    claims = config["method"]["claims"]
    top_n = args.top or config.get("top_n", 5)
    until = args.until or date.today().isoformat()
    since = args.since or (date.fromisoformat(until) - timedelta(days=config.get("lookback_days", 14))).isoformat()

    papers, errors = fetch_all(config["queries"], since, until, config.get("max_per_query", 100))

    data_dir = Path(config.get("data_dir") or SKILL_DIR / "data")
    db = open_db(data_dir / "seen.db")
    seen = {row[0] for row in db.execute("SELECT id FROM seen")}
    new = [p for p in papers if p["id"] not in seen]

    embedder = None
    if args.mode != "keyword":
        try:
            embedder = get_embedder(config.get("embedder", "none"))
        except Exception as e:  # missing package, or the model download failed
            errors.append(f"semantic search off, using keywords: {e}")

    ranked = rank_papers(new, claims, embedder=embedder, mode=args.mode)
    min_cos = config.get("min_cosine")
    if embedder is not None and min_cos is not None:
        ranked = [r for r in ranked if (r["cosine"] or 0) >= min_cos]
    ranked = [r for r in ranked if r["cosine"] is not None or (r["bm25"] or 0) > 0]
    picks = ranked[:top_n]

    method = config["method"].get("name", "your method")
    print(f"🔭 Prior-art radar · {since} → {until} · {len(papers)} papers, {len(new)} not reported before")
    if not picks:
        print(f"No new papers close to {method} this week.")
    for i, r in enumerate(picks, 1):
        p = r["paper"]
        sim = (f"cosine {r['cosine']:.2f}" if r["cosine"] is not None
               else f"{r['similarity']:.0%} of the claim's words")
        print(f"\n{i}. {p['title']} ({p['source']}, {p['date']})")
        claim = textwrap.shorten(claims[r["claim"]], 100, placeholder="…")
        quote = textwrap.shorten(highlight(p, claims[r["claim"]], embedder), 240, placeholder="…")
        print(f"   closest to claim {r['claim'] + 1}: {claim}")
        print(f'   "{quote}"')
        print(f"   {sim} · {p['url']}")
    if errors:
        print(f"\n⚠ {len(errors)} problem(s): {'; '.join(errors[:3])}")

    if not args.dry_run:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            db.executemany("INSERT OR IGNORE INTO seen VALUES (?,?,?,?)",
                           [(r["paper"]["id"], now, r["paper"]["title"], r["paper"]["url"]) for r in picks])
            db.commit()
        except sqlite3.Error as e:
            print(f"\n⚠ Couldn't save reported papers ({e}). Next run may repeat these.")
    db.close()


if __name__ == "__main__":
    main()
