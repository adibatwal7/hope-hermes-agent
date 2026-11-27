---
name: time-aware-memory
description: "Remember dated facts about Aditya's life and answer questions as of a date. Use when Aditya shares a status change (health, applications, research, deadlines) or asks 'what's the latest on...', 'am I cleared for...', 'where do I stand with...'."
version: 1.0.0
author: Aditya Batwal
---

# Time-aware memory

Facts carry a date and, when they describe something that changes, a `key`.
As of any date, only the newest fact for a key is used, so an old status
can't be retrieved as if it were current.

## Saving

When Aditya states something that will matter later and can change, save it
with today's date and a stable key (lowercase, dot-separated):

    python3 scripts/memory.py add "Final-round interview with Acme on Dec 3" --key job.acme-mle
    python3 scripts/memory.py add "Applied to Databricks, Solutions Engineer NYC" --key job.databricks-se

Keys to reuse: `health.<topic>`, `fitness.plan`, `job.<company>-<role>`,
`research.<topic>`, `visa.status`, `deadline.<name>`. One-off facts that never
go stale (preferences, people) take no key.

Tell Aditya what you saved, in one line, with the key.

## Answering

    python3 scripts/memory.py ask "Where do I stand with Acme?"
    python3 scripts/memory.py ask "..." --as-of 2026-10-20     # what was true then
    python3 scripts/memory.py list --key job.acme-mle           # full history

Answer only from the facts printed, cite their dates, and say when the
newest fact is old enough that it may be out of date. If nothing relevant
comes back, say you don't have it in memory; never guess.

## Safety

- Never save passwords, ID numbers, card numbers or anyone else's private
  details.
- Health facts are private: save them under `health.<topic>` keys. The
  `--answer` option never sends `health.*` facts to the LLM; answer those from
  the printed facts yourself and never send them anywhere outside this chat.
- Delete or change facts only when Aditya asks.
