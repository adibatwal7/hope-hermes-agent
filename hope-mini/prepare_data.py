"""Build Hope-mini's training data.

Two sources, both written to hope-mini/data/ (gitignored; personal data):

1. Your own good conversations, one JSON object per line, either
   {"messages": [{"role": "user", ...}, {"role": "assistant", ...}, ...]}
   or {"user": "...", "assistant": "..."}.
       python3 hope-mini/prepare_data.py build --raw hope-mini/data/raw.jsonl

2. Distillation: a strong "teacher" model answers your prompts in Hope's
   voice (SOUL.md as the system prompt). Read the samples before training on
   them, and check the teacher's terms allow training on its outputs.
       python3 hope-mini/prepare_data.py distill --prompts hope-mini/data/prompts.jsonl \
           --teacher deepseek/deepseek-v4-pro --out hope-mini/data/distilled.jsonl
       python3 hope-mini/prepare_data.py build --raw hope-mini/data/raw.jsonl hope-mini/data/distilled.jsonl

`build` adds the system prompt, scrubs obvious secrets/PII, drops duplicates
and near-empty replies, and writes a deterministic 90/10 train/val split.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "hope-mini" / "data"

SCRUB = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), "[API_KEY]"),
    (re.compile(r"\b\d{6,}:[A-Za-z0-9_\-]{30,}\b"), "[BOT_TOKEN]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"), "[PHONE]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
]


def scrub(text):
    for pattern, repl in SCRUB:
        text = pattern.sub(repl, text)
    return text


def system_prompt(soul_path, max_chars=6000):
    """SOUL.md, trimmed: a small model has a small context budget."""
    text = Path(soul_path).read_text(encoding="utf-8")
    return text[:max_chars]


def normalize_row(row):
    if "messages" in row:
        msgs = [m for m in row["messages"] if m.get("role") in ("user", "assistant") and m.get("content")]
    elif "user" in row and "assistant" in row:
        msgs = [{"role": "user", "content": row["user"]}, {"role": "assistant", "content": row["assistant"]}]
    else:
        return None
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    return [{"role": m["role"], "content": scrub(m["content"].strip())} for m in msgs]


def build(raw_paths, soul_path, min_reply_chars=20, val_fraction=0.1):
    system = {"role": "system", "content": system_prompt(soul_path)}
    seen, examples = set(), []
    for path in raw_paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            msgs = normalize_row(json.loads(line))
            if not msgs or len(msgs[-1]["content"]) < min_reply_chars:
                continue
            digest = hashlib.sha1(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            examples.append((digest, [system] + msgs))
    # Split by hash, not by position, so adding data never reshuffles val.
    train = [m for d, m in examples if int(d[:8], 16) / 0xFFFFFFFF >= val_fraction]
    val = [m for d, m in examples if int(d[:8], 16) / 0xFFFFFFFF < val_fraction]
    return train, val


def distill(prompts_path, teacher, soul_path, out_path):
    from rag.llm import chat

    system = system_prompt(soul_path)
    out = Path(out_path)
    done = set()
    if out.exists():
        done = {json.loads(l)["user"] for l in out.read_text().splitlines() if l.strip()}
    with out.open("a") as f:
        for line in Path(prompts_path).read_text().splitlines():
            if not line.strip():
                continue
            prompt = json.loads(line)["prompt"]
            if prompt in done:
                continue
            reply = chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                         model=teacher, temperature=0.4, max_tokens=700)
            f.write(json.dumps({"user": prompt, "assistant": reply["text"], "teacher": teacher}) + "\n")
            f.flush()
            print(f"✓ {prompt[:60]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prepare Hope-mini training data.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--raw", nargs="+", required=True)
    b.add_argument("--soul", default=str(ROOT / "soul" / "SOUL.md"))
    d = sub.add_parser("distill")
    d.add_argument("--prompts", required=True)
    d.add_argument("--teacher", required=True)
    d.add_argument("--soul", default=str(ROOT / "soul" / "SOUL.md"))
    d.add_argument("--out", default=str(DATA / "distilled.jsonl"))
    args = ap.parse_args(argv)

    DATA.mkdir(parents=True, exist_ok=True)
    if args.cmd == "distill":
        distill(args.prompts, args.teacher, args.soul, args.out)
        return
    train, val = build(args.raw, args.soul)
    for name, rows in (("train", train), ("val", val)):
        with (DATA / f"{name}.jsonl").open("w") as f:
            for msgs in rows:
                f.write(json.dumps({"messages": msgs}) + "\n")
    print(f"train: {len(train)}  val: {len(val)}  -> {DATA}")
    if len(train) < 200:
        print("⚠ Under ~200 examples, expect style mimicry at best. Collect or distill more.")


if __name__ == "__main__":
    main()
