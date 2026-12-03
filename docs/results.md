# Results

Every number here was measured; each section says what's still pending.
Rows are recorded as they were measured at the time; the labels are personal
and gitignored, so the job-ranker numbers can only be re-run on my machine.

## 1. Job ranker (measured)

Hand-labelled postings ("would I apply to this today?"), labelled blind to
score and shuffled. Each sample is stratified: the ranker's top 25, a random
25 from the rest, and 10 filtered-out jobs. The dev set merges two such
samples (different seeds, overlapping top 25), so it has 94 unique postings.

Limits: one labeller; small n; the stratification includes the ranker's own
top 25, which favours the ranker over the baseline; one role (same company
and title) appears in both dev and held-out as separate postings.

### Dev set (used for tuning): 94 postings, 29 good fits, random ≈ 0.31

| Version | p@5 | p@10 | AP | Notes |
|---|---|---|---|---|
| title-only baseline | 0.40 | 0.60 | 0.62 | |
| v1 ranker | 0.80 | 0.70 | 0.65 | |
| tuned ranker | 1.00 | 0.70 | 0.74 | removed `stripe` from skills (company-name leakage), skills_cap 8→5, entry_level 1→2 |
| + location eligibility filter | 1.00 | 0.70 | 0.72 | baseline drops to 0.60 too; 2 "yes" labels were UK roles |
| + `staff+`/`senior+` filter, US state names allowed | 1.00 | 0.80 | 0.75 | baseline 0.40 → 0.60 p@5, AP 0.64; fixes found in dev error analysis |
| + broader non-US blocklist (Denmark, Netherlands, China, ...) | 1.00 | 0.80 | 0.74 | baseline AP 0.63; an Aarhus role reached the live top 5; 1 more "yes" label (Amsterdam) now filtered |

### Held-out test: 60 postings, 30 good fits, no postings shared with dev, labelled after tuning

| Version | p@5 | p@10 | AP |
|---|---|---|---|
| title-only baseline (frozen config) | 1.00 | 0.90 | 0.91 |
| tuned ranker (frozen config) | 1.00 | 1.00 | 0.95 |
| title-only + eligibility filter | 1.00 | 0.90 | 0.88 |
| tuned ranker + eligibility filter | 1.00 | 1.00 | 0.93 |
| title-only + broader blocklist | 1.00 | 0.90 | 0.85 |
| tuned ranker + broader blocklist (current) | 1.00 | 1.00 | 0.91 |

The eligibility filter is a product rule (only roles I can legally take), added
after the test and not tuned on it. It costs AP because jobs I labelled
"yes" outside the US (London, Dublin, later also China and Oslo) are filtered: the labels answered "would I want
this?", the filter answers "can I take this?".

p@5 and p@10 hit the ceiling for both systems on the held-out set, so AP is the
metric that discriminates.

### Bootstrap 95% CI for AP(ranker) − AP(title-only), current config

1,000 resamples of postings with replacement; percentile interval around the
point estimate.

| Set | Point diff | 95% CI |
|---|---|---|
| Dev (tuned on) | +0.10 | +0.02 to +0.30 |
| Held-out | +0.07 | −0.003 to +0.22 |

The dev interval excludes zero, but dev was used for tuning, so it's
optimistic. On held-out data the gain is positive but the interval crosses
zero at n = 60: promising, not yet significant.

    python3 eval/evaluate.py --bootstrap
    python3 eval/evaluate.py --labels test_labels.jsonl --bootstrap

## 2. Retrieval engine on BEIR SciFact (measured)

300 test claims over 5,183 scientific abstracts, expert relevance judgments.
Embedder: sentence-transformers/all-MiniLM-L6-v2. Run on a MacBook CPU.

| Mode | nDCG@10 | Recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|
| keyword (BM25, light stemming) | 0.685 | 0.811 | 0.652 | 6 |
| semantic (MiniLM embeddings) | 0.648 | 0.788 | 0.607 | 13 |
| hybrid (RRF of both) | **0.703** | **0.826** | **0.672** | 13 |

Hybrid is best on all three metrics, but the gain over keyword search is
small (+0.018 nDCG@10) and per-query significance wasn't tested. On this
scientific dataset, the small embedding model alone is weaker than keyword
search; fusing them still helps.

    python -m rag.benchmark        # raw numbers: docs/rag_benchmark.json

## 3. Time-aware memory (pending: needs a real question set)

`eval/memory_eval.py` compares naive RAG with time-aware retrieval on dated
questions (accuracy@1, recall@3, stale@1). The bundled set is synthetic (a
fictional person) and only checks the pipeline. Real numbers need ~50 dated
questions written from my own notes, kept in `eval/data/` (gitignored).

## 4. Prior-Art Radar time-travel test (pending: needs the two papers)

`skills/prior-art-radar/scripts/timetravel.py` checks whether the radar would
have surfaced the two prior-art papers I found by hand for the lab. Add their
IDs to `timetravel.ground_truth` in the private config and run it. With two
papers it's a case study: report their ranks, not a percentage.

## 5. Hope-mini (pending: not trained)

See `hope-mini/README.md` for the pipeline and what will be reported.
