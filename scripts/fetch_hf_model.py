#!/usr/bin/env python3
"""Downloads from Hugging Face the files `quern` needs for a GPT-2-family
model (config.json, vocab.json, merges.txt, model.safetensors) and saves
them to a local folder, ready for `quern --model-dir DIR "prompt"`.

Uses only the standard library (urllib): no dependency to install,
consistent with the Rust project's "no dependencies" philosophy.

Works with any Hugging Face repo that publishes those four files in
safetensors format for the GPT2LMHeadModel architecture (e.g. "gpt2",
"distilgpt2", "gpt2-medium"). If the repo only publishes
"pytorch_model.bin" (no "model.safetensors"), this script isn't enough: it
would need a separate converter, which quern doesn't provide.

Usage:
    python3 scripts/fetch_hf_model.py --repo distilgpt2 --out models/distilgpt2
"""
import argparse
import os
import urllib.request

FILES = ["config.json", "vocab.json", "merges.txt", "model.safetensors"]


def fetch(repo: str, filename: str, out_dir: str) -> None:
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    dest = os.path.join(out_dir, filename)
    print(f"scarico {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="repo Hugging Face, es. distilgpt2")
    ap.add_argument("--out", required=True, help="cartella locale di destinazione")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for filename in FILES:
        fetch(args.repo, filename, args.out)
    print(f"fatto: modello pronto in {args.out}")


if __name__ == "__main__":
    main()
