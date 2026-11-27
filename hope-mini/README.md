# Hope-mini: a small local model for the easy half of Hope's traffic

**Status: code written; data prep, the routing proxy and the training label
masking are unit-tested; the model is not trained yet.** No quality or cost
numbers exist until the steps below are run. Don't quote any.

## Why

Most messages to a personal agent are short ("good morning", "thanks", "I
finished my workout"). Sending them to a frontier model costs money and
latency for no gain. Hope-mini is a ~1.5B open model fine-tuned with QLoRA to
answer those in Hope's voice, running free on the VPS CPU. A router sends
everything else (tools, research, writing, long messages) to the cloud model.

## Pipeline

| Step | File | Runs on |
|---|---|---|
| 1. Collect good conversations, or distill from the cloud model in Hope's voice | `prepare_data.py distill` | Mac |
| 2. Add SOUL.md as system prompt, scrub secrets/PII, dedupe, 90/10 split | `prepare_data.py build` | Mac |
| 3. QLoRA fine-tune (4-bit NF4 base, rank-16 adapters on all linear layers, loss on the reply only) | `train_qlora.py` | Colab GPU |
| 4. Merge adapter, convert to GGUF Q4_K_M, serve with llama-server | `merge_and_export.py` | Colab, then VPS |
| 5. Route easy turns local, the rest to the cloud, with fallback | `router.py serve` | VPS |
| 6. Evaluate: pairwise LLM judge (both orders), rule checks, latency | `eval_mini.py` | Mac |

## Commands

```bash
# 1-2. Data (hope-mini/data/ is gitignored)
python3 hope-mini/prepare_data.py distill --prompts hope-mini/data/prompts.jsonl \
    --teacher deepseek/deepseek-v4-pro
python3 hope-mini/prepare_data.py build --raw hope-mini/data/distilled.jsonl

# 3. In Colab (GPU runtime), after uploading the repo and data:
!pip install -q -r hope-mini/requirements-train.txt
!python hope-mini/train_qlora.py --base Qwen/Qwen2.5-1.5B-Instruct

# 4. See the docstring of merge_and_export.py for the llama.cpp steps.

# 5. On the VPS
python3 hope-mini/router.py route "good morning"          # -> local
python3 hope-mini/router.py route "draft a cover letter"  # -> cloud
python3 hope-mini/router.py serve --port 8090
python3 hope-mini/router.py stats                         # % of traffic served locally

# 6. Evaluate against the cloud model
python3 hope-mini/eval_mini.py --candidate-url http://127.0.0.1:8081/v1 \
    --reference-model deepseek/deepseek-v4-pro --judge-model <different family>
```

## What to report (once it's run)

- Win/tie/loss vs the cloud model on `prompts.example.jsonl` (judge in both
  orders), plus rule violations for each model.
- Share of real traffic the router sent local (`router.py stats`) and the
  resulting cloud-token saving.
- Training/validation loss from `out/train_metrics.json`.

## Honest limits

- Distilled data teaches the student the teacher's mistakes too; the judge
  compares against the teacher, so it can't detect errors they share.
- Small models are weak at tool calling, so the router strips tools from
  local requests and keeps all tool work in the cloud.
- An LLM judge has biases (length, position); both-order judging fixes
  position bias only.
