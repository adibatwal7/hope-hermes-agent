"""Merge the trained LoRA adapter into the base model so llama.cpp can
convert it to GGUF (a quantized file that runs on CPU).

    python hope-mini/merge_and_export.py --base Qwen/Qwen2.5-1.5B-Instruct \
        --adapter hope-mini/out/adapter --out hope-mini/out/merged

Then, with llama.cpp (https://github.com/ggml-org/llama.cpp):
    python convert_hf_to_gguf.py hope-mini/out/merged --outfile hope-mini.f16.gguf
    ./llama-quantize hope-mini.f16.gguf hope-mini.Q4_K_M.gguf Q4_K_M
    ./llama-server -m hope-mini.Q4_K_M.gguf --port 8081 --ctx-size 4096
llama-server speaks the OpenAI API at http://127.0.0.1:8081/v1, which is
what router.py and eval_mini.py expect. A 1.5B model at Q4_K_M is about
1 GB and fits next to Hermes on the 4 GB VPS.
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default="hope-mini/out/adapter")
    ap.add_argument("--out", default="hope-mini/out/merged")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.out)
    print(f"Merged model saved to {args.out}")


if __name__ == "__main__":
    main()
