<img width="1672" height="941" alt="hermes-agent-thumb" src="https://github.com/user-attachments/assets/2bf2a3e0-1aeb-4d81-9849-5dc65c3e36a4" />

# H.O.P.E: a personal AI agent that's measured, not just built

Hope is my personal AI agent. She runs 24/7 on a VPS, talks to me on
Telegram, reads my Notion through MCP, and gains skills one at a time. Each
skill ships with an evaluation, and every number in this README was measured
(see [docs/results.md](docs/results.md)).

> Hope runs on [Hermes Agent](https://github.com/NousResearch/hermes-agent), an
> open-source agent framework by Nous Research. **This repo contains only what
> I designed and built on top of it:** the skills, a small retrieval engine,
> the evaluation harnesses, the fine-tuning pipeline, and Hope's operating rules.

## What's in here

| Part | What it does | Status |
|---|---|---|
| [Job discovery](skills/job-discovery) | Weekday 8:30 AM briefing: new roles from 29 companies' public job boards, ranked with a reason for every point | **Live**, evaluated on 154 hand-labelled postings |
| [RAG engine](rag) | Chunking, BM25, embeddings, hybrid search (Reciprocal Rank Fusion), ranking metrics; shared by the skills below | Benchmarked on BEIR SciFact: hybrid nDCG@10 0.703 vs 0.685 keyword, 0.648 embeddings |
| [Prior-Art Radar](skills/prior-art-radar) | Weekly arXiv + PubMed scan for papers that overlap my lab's research method, with the matching claim and sentence | Deployed on the server with a weekly Monday schedule; time-travel eval not run yet |
| [Time-aware memory](skills/memory) | Dated facts where newer facts replace older ones, so a question about a changing status never gets last month's answer | Deployed as a Hope skill; real eval set not written yet |
| [Hope-mini](hope-mini) | QLoRA fine-tune of a ~1.5B model for easy messages, plus a router that keeps hard ones on the cloud model | Code written; data prep, routing proxy and label masking unit-tested; **not trained yet** |
| [SOUL](soul/SOUL.template.md) | Hope's rules: honesty, approval before any irreversible action, prompt-injection defence | In use |

## Architecture

    Telegram ──▶ Hermes Agent (Docker on a Hostinger VPS) ──▶ OpenRouter (DeepSeek V4 Pro)
                   │   ▲                                         ▲
                   │   └── Notion (MCP)                          │ fallback
                   │                                     hope-mini/router.py ──▶ Hope-mini (llama.cpp, CPU)
                   ▼
            Hermes cron + skills (this repo)
            ├── job-discovery ──▶ Greenhouse · Lever · Ashby APIs ──▶ rank.py ──▶ SQLite "seen"
            ├── prior-art-radar ──▶ arXiv · PubMed ──▶ rag/ hybrid search ──▶ weekly digest
            └── time-aware-memory ──▶ SQLite facts (date, key) ──▶ rag/ search, as-of filter
                                    │
            eval/ + tests/ ─────────┘  labelled data, metrics, bootstrap CIs, 55 unit tests

## Skill 1: job discovery (live)

A real morning message:

    1. Solutions Engineer — databricks (New York City, New York · Chicago, Illinois)
       score 7.0: title matches 'solutions engineer'; 3 skills: python, sql, agent;
       entry-level (recent graduate); preferred location: new york
       https://databricks.com/company/careers/open-positions/job?gh_jid=8886384002

How it works: three ATS APIs are normalized into one job shape, already-seen
postings are skipped via SQLite, hard filters drop senior and ineligible roles
("Remote - Brazil" counts as Brazil, not remote), weighted signals score the
rest, and the same role posted in several cities is collapsed into one line.

**Evaluation.** I labelled postings blind to score ("would I apply today?"),
tuned on a dev set, then evaluated once on a frozen held-out set.

| Set | Postings | Ranker AP | Title-only baseline AP | AP diff (95% bootstrap CI) |
|---|---|---|---|---|
| Dev (used for tuning) | 94 | 0.74 | 0.63 | +0.10 (+0.02 to +0.30) |
| Held-out | 60 | 0.91 | 0.85 | +0.07 (−0.003 to +0.22) |

What error analysis found: **feature leakage** ("stripe" in my skills list
gave every Stripe posting a free match on the company name), **skill
stuffing** (buzzword-heavy descriptions outranked better fits), an
under-weighted **entry-level signal**, a tokenizer edge case (`Staff+`
slipped past the `staff` filter; now its own filter term), and a **silent cron
failure** after daylight saving ended (fixed by scheduling at both UTC
offsets).

Honest limits: one labeller; small samples; the held-out gain is positive but
not significant at n = 60; each sample includes the ranker's own top 25, which
favours the ranker over the baseline; and one role (same company and title)
appears in both sets as separate postings.

## Skill 2: Prior-Art Radar

Early in a lab project I found, by hand, two published papers that overlapped
the contribution we were planning, and we redirected before building it. The
radar does that search weekly:

1. Fetch the last two weeks of arXiv and PubMed for the method's topic.
2. Rank every abstract against each claim of the method (kept in a private
   config) with hybrid search: BM25 and embeddings fused by RRF. A paper that
   matches several claims beats one that matches a single claim weakly.
3. Report the closest few, each with the claim it matches and the abstract
   sentence that matches it. It reports similarity, not overlap: deciding
   whether a paper actually overlaps is left to me.

**Time-travel evaluation:** give the radar the literature from before those
two papers appeared, add them to the pool, and see where they rank. This
reuses a real discovery as ground truth.

## Skill 3: time-aware memory

Plain RAG over personal notes retrieves outdated facts as confidently as
current ones. Every fact here has a date and, for things that change, a key
(`job.acme-mle`, `research.method-notes`). As of any date, only the newest fact
per key is visible, and the facts the LLM answers from carry their dates.

    $ memory.py ask "Should I follow up with Acme?" --as-of 2026-10-20
      [F1] 2026-10-05 (job.acme-mle) Applied to Acme for the ML engineer role
    $ memory.py ask "Should I follow up with Acme?" --as-of 2026-10-20 --naive
      [F1] 2026-10-05 (job.acme-mle) Applied to Acme for the ML engineer role
      [F2] 2026-11-20 (job.acme-mle) Acme rejected me after the final round   ← a fact from the future

The evaluation compares naive and time-aware retrieval on dated questions
(accuracy@1, recall@3, and **stale@1**: how often the top fact is the right
topic from the wrong time).

## Hope-mini: QLoRA + routing

Most messages to an agent are short ("thanks", "done with my workout"), and
paying a frontier model for them wastes money. The pipeline:

1. Distill replies in Hope's voice.
2. Scrub secrets and PII.
3. QLoRA-fine-tune Qwen2.5-1.5B: 4-bit NF4 base, rank-16 adapters, loss on
   the reply only.
4. Export it to GGUF for CPU.
5. Route easy turns to it through an OpenAI-compatible proxy, with automatic
   fallback to the cloud model.

The evaluation is a pairwise LLM judge run in both orders, to cancel position
bias, plus rule checks for false action claims and skipped approvals. It
isn't trained yet, so there are no results to claim.

## Run it

Python 3.10+. Everything except embeddings and training uses the standard library.

```bash
pip install numpy                                 # the only test dependency
python -m unittest discover -s tests              # 55 tests, offline

# Job discovery
cp skills/job-discovery/config.example.json skills/job-discovery/config.json
python3 skills/job-discovery/scripts/discover.py --dry-run --top 10
python3 eval/evaluate.py --bootstrap

# Retrieval benchmark (downloads SciFact + MiniLM once)
pip install -r requirements.txt
python -m rag.benchmark

# Prior-Art Radar (copy the example config and describe your method)
python3 skills/prior-art-radar/scripts/radar.py --dry-run
python3 skills/prior-art-radar/scripts/timetravel.py

# Memory
python3 skills/memory/scripts/memory.py add "..." --key topic.status
python3 skills/memory/scripts/memory.py ask "..." --as-of 2026-11-01
python3 eval/memory_eval.py
```

Server deployment (Hermes container, permissions, cron schedules that survive
daylight saving): [deploy/README.md](deploy/README.md).

## Repo layout

    rag/                    chunk, text, bm25, embed, index (hybrid/RRF), metrics, llm client, benchmark
    skills/job-discovery/   ATS fetchers, ranker, daily discovery
    skills/prior-art-radar/ arXiv/PubMed fetchers, radar, time-travel eval
    skills/memory/          time-aware memory store + CLI, synthetic example set
    hope-mini/              data prep, QLoRA training, merge/export, router, judge eval
    eval/                   job-ranker and memory evaluations
    tests/                  unit tests for the core logic (no network needed)
    deploy/                 server notes and Hermes cron wrappers
    docs/results.md         every measured result, including what didn't help

## Principles

- **Approval before action.** Hope never sends, applies, deletes or pays
  without my explicit yes.
- **Measured, not claimed.** No quality claim without an evaluation on held-out data.
- **Untrusted input is data.** Job posts, abstracts and web pages never give
  Hope instructions.
- **Private stays private.** Configs with personal or unpublished research
  details, labels and memories are gitignored.

## Roadmap

- [x] Job discovery, running daily, evaluated with a held-out set and bootstrap CIs
- [x] RAG engine with hybrid search and ranking metrics
- [x] Prior-Art Radar, time-aware memory, Hope-mini pipeline
- [x] Unit tests for the core logic (pass on Python 3.10 and 3.13)
- [x] SciFact retrieval benchmark (keyword vs embeddings vs hybrid)
- [ ] Radar time-travel test
- [ ] 50 real dated questions for the memory eval
- [ ] Train Hope-mini and evaluate it against the cloud model
- [ ] Outreach drafts with a human approval gate
- [ ] Voice and a 3D avatar (Blender + React Three Fiber)

## Author

Aditya Batwal · [GitHub](https://github.com/adibatwal7) · [LinkedIn](https://linkedin.com/in/adityabatwal)
