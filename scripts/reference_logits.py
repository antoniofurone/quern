#!/usr/bin/env python3
"""Computes reference next-token logits for a prompt against the real
Hugging Face `transformers` library, for issue #159: a numeric-parity
check against a real reference implementation, not just the existing
test suite's internal-coherence checks (byte-identical output across
runs, GPU vs. CPU agreement, KV-cache-incremental vs. single-pass
agreement) which never compute or compare against a reference model's
own logits at all.

This is a *generator*, run by hand, not part of `cargo test`: its
output is a short list of `(token_id, logit)` pairs meant to be pasted
directly into the corresponding `arch/*.rs` family's
`logits_match_real_transformers_reference` test as a hardcoded
literal, the same way `text/sp_bpe.rs`'s `encode_matches_known_gemma_ids`
test hardcodes token ids computed once by an independent tokenizer
library rather than loading a fixture file at test time. Re-run it
only when that test needs new numbers: a new family, a changed prompt,
or deliberately re-deriving the reference after a reference-worthy
change upstream in `transformers` itself.

Needs `token_ids` instead of a raw prompt string on purpose: letting
this script's own `AutoTokenizer` encode the prompt would risk a
mismatch with quern's hand-rolled tokenizer (e.g. a different special
token policy), which would silently compare two different inputs
instead of the same one. Get the ids quern itself produces by adding a
throwaway `eprintln!("{:?}", bpe.encode(prompt))` next to the relevant
arch module's test, running it, and removing it again -- that's how
every id list already hardcoded in this project's `arch/*.rs` tests
was obtained.

Loads with `dtype=torch.float32` deliberately: quern always widens
BF16 weights to `f32` before computing with them (see
`weights/safetensors.rs`'s module doc comment), so loading the
reference the same way, rather than at the checkpoint's native
(possibly BF16) dtype, compares quern's actual arithmetic against the
closest the real implementation can do in the same precision, instead
of introducing a dtype difference of its own into the comparison.

Needs `torch` and `transformers` installed -- neither is a dependency
quern itself ships (unlike `fetch_hf_model.py`/`bench.py`/`qualify.py`,
which stick to the standard library on purpose, see each script's own
docstring): this script is development tooling, run by hand, never
built or run as part of quern itself.

Usage:
    pip install torch transformers
    python3 scripts/reference_logits.py --model-dir models/distilgpt2 --token-ids 464,2068,7586,21831
"""
import argparse

import torch
from transformers import AutoModelForCausalLM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True, help="e.g. models/distilgpt2")
    parser.add_argument("--token-ids", required=True, help="comma-separated ids, from quern's own tokenizer -- see this script's docstring")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    ids = [int(x) for x in args.token_ids.split(",")]
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32)
    model.eval()

    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0, -1, :]

    values, indices = torch.topk(logits, args.top_k)
    for value, index in zip(values.tolist(), indices.tolist()):
        print(f"({index}, {value:.4f}),")


if __name__ == "__main__":
    main()
