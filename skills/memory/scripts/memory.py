"""Time-aware memory: dated facts, answers "as of" a date, newer facts win.

Plain RAG over personal notes goes wrong when facts change: "where do I stand
with Acme?" has one answer in October and another in December. Here every fact
has a date and an optional `key` (what it is about, e.g. "job.acme-mle"). As
of any date, a keyed fact is current only if no newer fact with the same key
exists by then; superseded facts are never retrieved.

    python3 scripts/memory.py add "Applied to Acme, ML engineer" --key job.acme-mle --date 2026-10-05
    python3 scripts/memory.py ask "Where do I stand with Acme?"          # as of today
    python3 scripts/memory.py ask "Where do I stand with Acme?" --as-of 2026-10-20
    python3 scripts/memory.py ask "..." --answer                     # grounded LLM answer with citations
    python3 scripts/memory.py import-notes ~/notes                   # dated markdown notes
    python3 scripts/memory.py list --key job.acme-mle                 # a key's history
"""
import argparse
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
for c in (SKILL_DIR.parent.parent, os.environ.get("HOPE_REPO"), "/opt/data/repos/hope-hermes-agent"):
    if c and (Path(c) / "rag" / "index.py").exists():
        sys.path.insert(0, str(c))
        break

from rag.chunk import chunk_text  # noqa: E402
from rag.embed import get_embedder  # noqa: E402
from rag.index import Index  # noqa: E402

DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def today():
    """Today's date where Aditya lives, not where the server is (UTC). An
    evening fact in New York must not be stamped with tomorrow's date."""
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo(os.environ.get("HOPE_TZ", "America/New_York"))).date().isoformat()


# ------------------------------------------------------------------ store --
def open_store(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS facts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        key TEXT, text TEXT NOT NULL, date TEXT NOT NULL,
        source TEXT, created_at TEXT)""")
    db.commit()
    return db


def add_fact(db, text, fact_date, key=None, source="manual"):
    if not DATE.match(fact_date):
        raise ValueError("date must be YYYY-MM-DD")
    cur = db.execute(
        "INSERT INTO facts (key, text, date, source, created_at) VALUES (?,?,?,?,?)",
        (key or None, text.strip(), fact_date, source,
         datetime.now(timezone.utc).isoformat(timespec="seconds")))
    db.commit()
    return cur.lastrowid


def all_facts(db):
    rows = db.execute("SELECT id, key, text, date, source FROM facts ORDER BY date, id")
    return [{"id": r[0], "key": r[1], "text": r[2], "date": r[3], "source": r[4]} for r in rows]


# ----------------------------------------------------------- time logic --
def current_ids(facts, as_of):
    """Ids of facts that are true as of `as_of`.

    Keyless facts count from their date onward. For a key, only the newest
    fact dated on or before `as_of` counts (ties: the later-added one).
    """
    latest = {}
    out = set()
    for f in facts:
        if f["date"] > as_of:
            continue
        if not f.get("key"):
            out.add(f["id"])
            continue
        best = latest.get(f["key"])
        if best is None or (f["date"], f["id"]) > (best["date"], best["id"]):
            latest[f["key"]] = f
    out.update(f["id"] for f in latest.values())
    return out


def build_index(facts, embedder=None):
    chunks = [{"chunk_id": f["id"], "doc_id": f["id"], "date": f["date"],
               "key": f.get("key"), "text": f["text"]} for f in facts]
    return Index(chunks, embedder=embedder)


def retrieve(index, facts, question, as_of, k=5, time_aware=True, mode="hybrid"):
    """time_aware=False is the naive-RAG baseline: every fact, any date."""
    if time_aware:
        ok = current_ids(facts, as_of)
        allowed = lambda c: c["doc_id"] in ok  # noqa: E731
    else:
        allowed = None
    return index.search(question, k=k, mode=mode, allowed=allowed)


# ----------------------------------------------------------------- answer --
ANSWER_PROMPT = """You answer questions about Aditya's life using ONLY the dated facts below.
Today is {as_of}. Facts are current as of today; older versions were removed.
Cite every claim with its fact id like [F12]. If the facts don't answer the
question, say "I don't have that in memory." Never guess. Be brief.

Facts:
{facts}

Question: {question}"""


PRIVATE_PREFIXES = ("health.",)


def answer(hits, question, as_of, model):
    """Sends the retrieved facts to an LLM, except private ones (health.*),
    which never leave the machine."""
    from rag.llm import chat

    shareable = [h for h in hits if not (h.chunk.get("key") or "").startswith(PRIVATE_PREFIXES)]
    facts = "\n".join(f"[F{h.chunk['doc_id']}] ({h.chunk['date']}) {h.chunk['text']}" for h in shareable)
    prompt = ANSWER_PROMPT.format(as_of=as_of, facts=facts or "(none)", question=question)
    return chat([{"role": "user", "content": prompt}], model=model)["text"]


# -------------------------------------------------------------- notes I/O --
def parse_note(path):
    """Markdown with optional front matter (date:, key:). Date falls back to a
    YYYY-MM-DD at the start of the filename."""
    text = path.read_text(encoding="utf-8", errors="replace")
    meta = {}
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip().strip("'\"")
            text = parts[2]
    m = re.match(r"(\d{4}-\d{2}-\d{2})", path.name)
    note_date = meta.get("date") or (m.group(1) if m else None)
    return note_date, meta.get("key"), text.strip()


def import_notes(db, folder):
    added, skipped = 0, []
    root = Path(folder).expanduser()
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root).as_posix()   # unique even when names repeat across folders
        note_date, key, text = parse_note(path)
        if not note_date or not DATE.match(note_date) or not text:
            skipped.append(rel)
            continue
        source = f"note:{rel}"
        if db.execute("SELECT 1 FROM facts WHERE source = ?", (source,)).fetchone():
            continue  # already imported
        # A keyed note is one fact (a status that later notes replace);
        # an unkeyed note is split into chunks that all stay true.
        pieces = [text] if key else chunk_text(text, size=120, overlap=20)
        for piece in pieces:
            add_fact(db, piece, note_date, key=key, source=source)
            added += 1
    return added, skipped


# -------------------------------------------------------------------- CLI --
def main(argv=None):
    ap = argparse.ArgumentParser(description="Time-aware memory.")
    ap.add_argument("--db", default=os.environ.get("HOPE_MEMORY_DB", str(SKILL_DIR / "data" / "memory.db")))
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="remember a dated fact")
    a.add_argument("text")
    a.add_argument("--key", help="what it's about, e.g. job.acme-mle (newer facts replace older ones)")
    a.add_argument("--date", default=None, help="YYYY-MM-DD (default: today in HOPE_TZ)")
    a.add_argument("--source", default="manual")

    q = sub.add_parser("ask", help="retrieve facts true as of a date")
    q.add_argument("question")
    q.add_argument("--as-of", default=None, help="YYYY-MM-DD (default: today in HOPE_TZ)")
    q.add_argument("--k", type=int, default=5)
    q.add_argument("--naive", action="store_true", help="ignore dates (baseline)")
    q.add_argument("--embedder", default=os.environ.get("HOPE_EMBEDDER", "none"))
    q.add_argument("--answer", action="store_true", help="LLM answer grounded in the facts")
    q.add_argument("--model", default=os.environ.get("HOPE_MODEL", "deepseek/deepseek-v4-pro"))

    n = sub.add_parser("import-notes", help="import dated markdown notes")
    n.add_argument("folder")

    ls = sub.add_parser("list", help="list facts")
    ls.add_argument("--key")

    args = ap.parse_args(argv)
    db = open_store(Path(args.db))

    if getattr(args, "date", "unset") is None:
        args.date = today()
    if getattr(args, "as_of", "unset") is None:
        args.as_of = today()

    if args.cmd == "add":
        fid = add_fact(db, args.text, args.date, args.key, args.source)
        print(f"Saved F{fid} ({args.date}{', ' + args.key if args.key else ''}).")
    elif args.cmd == "import-notes":
        added, skipped = import_notes(db, args.folder)
        print(f"Imported {added} fact(s).")
        if skipped:
            print(f"Skipped {len(skipped)} note(s) without a date: {', '.join(skipped[:5])}")
    elif args.cmd == "list":
        for f in all_facts(db):
            if args.key and f["key"] != args.key:
                continue
            print(f"F{f['id']}  {f['date']}  {f['key'] or '-':<20} {f['text'][:100]}")
    elif args.cmd == "ask":
        if not DATE.match(args.as_of):
            raise SystemExit("--as-of must be YYYY-MM-DD")
        facts = all_facts(db)
        if not facts:
            print("Memory is empty.")
            return
        index = build_index(facts, get_embedder(args.embedder))
        hits = retrieve(index, facts, args.question, args.as_of, args.k, time_aware=not args.naive)
        if not hits:
            print("I don't have that in memory.")
            return
        if args.answer:
            print(answer(hits, args.question, args.as_of, args.model))
            print()
        print(f"Facts as of {args.as_of}:")
        for h in hits:
            c = h.chunk
            print(f"  [F{c['doc_id']}] {c['date']} {('(' + c['key'] + ') ') if c['key'] else ''}{c['text'][:160]}")
    db.close()


if __name__ == "__main__":
    main()
