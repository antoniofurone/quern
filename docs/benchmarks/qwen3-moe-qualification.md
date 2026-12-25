# Qwen3 MoE qualification (issue #65)

**Status: config/tensor-name dispatch confirmed locally, 2026-12-25;
the actual forward pass against real weights is still not yet run.**
The MoE forward pass itself (routing + per-expert SwiGLU) landed in
`src/qwen3.rs`, and its routing math (`ops::moe_topk`) is unit-tested
against known inputs. What's new since this file was first written:
fetching both real checkpoints' `config.json`/
`model.safetensors.index.json` directly (no weight data, just
metadata — small enough to do locally) and exhaustively cross-checking
every tensor name `Qwen3Model::load` would generate against the real
`weight_map` turned up a real bug, now fixed — see point 1 below. The
forward pass itself, against actual weight data, still needs rented
hardware; neither checkpoint fits this project's own dev machine (30B+
total params), so that part is a cloud-hardware question, not a local
one, the same way issue #61's GPU correctness check was.

## Question being answered

1. **Does it load and run at all against the real checkpoint?** Every
   expert's tensor names (`mlp.gate.weight`, `mlp.experts.{e}.
   {gate,up,down}_proj.weight`) were derived from the real
   `config.json`/`model.safetensors.index.json` (see
   `docs/models/qwen3.md`'s "MoE" section) and, as of 2026-12-25,
   exhaustively resolved against both real checkpoints' actual
   `weight_map` (zero missing, zero unaccounted-for, on either
   checkpoint) — not just derived and left unchecked. That same pass
   also caught a real dispatch bug: both real checkpoints report
   `config.json`'s `model_type` as `"qwen3_moe"`, which `generate.rs`'s
   family dispatcher didn't list at all, so either checkpoint would
   have silently fallen through to the GPT-2 loader and failed with a
   confusing, wrong-family error instead of ever reaching
   `Qwen3Model::load`. Fixed, with a regression test that needs no real
   weights to catch it (see `docs/models/qwen3.md`'s own note on this).
   What's **still** unconfirmed: whether the forward pass runs
   correctly against the *real tensor data* (not just real tensor
   *names*) — a missing/misnamed tensor fails loudly at load time by
   design (see `qwen3.rs`'s `load`), but a shape mismatch or a wrong
   per-expert weight only shows up once actual data is loaded and run.
2. **Does generation actually produce coherent text?** Per the standing
   convention from here on (see root README's "Known limitations and
   roadmap" section): this needs both a throughput number *and* a
   qualitative read of real responses
   (`python3 scripts/qualify.py --model-dir <path>`), not throughput
   alone — this is the first model qualified under that convention.
3. **Does the "~3B active of 30B total" claim hold up in practice?**
   Decode throughput compared against a similarly-active-param dense
   model already measured (e.g. `Qwen3-0.6B`'s own numbers), not just
   taken on faith from the parameter-count marketing framing.

## How to run this

Same shape as issue #61's qualification, once a suitable instance is up
(`cloud/runpod/` is the default platform — see its README):

```bash
cloud/runpod/run_gpu_qualification.sh   # not yet adapted for this -- see note below
python3 scripts/qualify.py --model-dir models/Qwen3-30B-A3B
```

**Note:** `cloud/runpod/remote/gpu_matmul_check.sh` today only runs
issue #61's bare matmul correctness test (`cargo test --features gpu
gpu::`), not a full model download + `quern serve` + `qualify.py` run.
Adapting it (or writing a parallel script) for an actual model
qualification — downloading a 30B+-param checkpoint, which itself needs
enough disk/RAM on the rented instance to hold it — is part of actually
running this, not done yet.

## Result

_(to fill in once this actually runs)_

- Date:
- Instance:
- Checkpoint: `Qwen3-30B-A3B` or `Qwen3-235B-A22B`
- Load: pass/fail
- Throughput: prefill/decode tokens-per-sec
- Quality: summary of `qualify.py`'s output (link the raw JSON report in
  `raw/`), not just a pass/fail
- Follow-up: compare against issue #77's GPU-wiring work once that
  exists — MoE's per-expert matmuls are exactly the kind of workload
  that benefits most from GPU + batching (#64) together.
