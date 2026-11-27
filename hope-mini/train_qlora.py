"""QLoRA fine-tune of a small open model into Hope-mini. Run on a GPU
(Google Colab's free T4 is enough for a 1.5B model).

In Colab:
    !pip install -q -r hope-mini/requirements-train.txt
    !python hope-mini/train_qlora.py --base Qwen/Qwen2.5-1.5B-Instruct

What QLoRA means here:
- the base model's weights are loaded in 4-bit NF4 and frozen,
- small low-rank adapter matrices (LoRA, rank 16) are added to every linear
  layer and are the only weights trained,
- so a 1.5B model trains in a few GB of GPU memory.

Only the final assistant reply in each example is trained on (the system
prompt and the user turn are masked with -100), so the model learns to
answer like Hope, not to predict the user.
"""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_rows(path):
    return [json.loads(l)["messages"] for l in Path(path).read_text().splitlines() if l.strip()]


def tokenize_example(messages, tok, max_len):
    full = tok.apply_chat_template(messages, tokenize=False)
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    ids = tok(full, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    n_prompt = min(len(tok(prompt, add_special_tokens=False)["input_ids"]), len(ids))
    labels = [-100] * n_prompt + ids[n_prompt:]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", default=str(HERE / "data" / "train.jsonl"))
    ap.add_argument("--val", default=str(HERE / "data" / "val.jsonl"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments)

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype),
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def to_dataset(path):
        rows = [tokenize_example(m, tok, args.max_len) for m in load_rows(path)]
        return Dataset.from_list([r for r in rows if any(x != -100 for x in r["labels"])])

    train_ds, val_ds = to_dataset(args.train), to_dataset(args.val)
    print(f"train {len(train_ds)} · val {len(val_ds)}")

    batch, accum = 2, 8
    total_steps = math.ceil(math.ceil(len(train_ds) / (batch * accum)) * args.epochs)
    warmup = max(1, round(0.05 * total_steps))  # 5% warmup, as an integer step count

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
            per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
            gradient_accumulation_steps=accum, lr_scheduler_type="cosine", warmup_steps=warmup,
            logging_steps=10, eval_strategy="epoch", save_strategy="epoch",
            save_total_limit=1, bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
            optim="paged_adamw_8bit", report_to="none"),
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    metrics = trainer.evaluate()
    print(metrics)

    adapter = Path(args.out) / "adapter"
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    (Path(args.out) / "train_metrics.json").write_text(json.dumps(
        {"base": args.base, "epochs": args.epochs, "lr": args.lr, "rank": args.rank,
         "train_examples": len(train_ds), "val_examples": len(val_ds), **metrics}, indent=2))
    print(f"Adapter saved to {adapter}. Next: merge_and_export.py")


if __name__ == "__main__":
    main()
