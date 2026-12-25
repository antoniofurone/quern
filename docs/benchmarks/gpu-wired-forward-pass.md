# GPU-wired forward pass: correctness + throughput tradeoff (issue #77)

**Status: not yet run.** `src/gpu.rs`'s `Matmul` dispatcher is wired
into every `matmul_wt` call site in `src/qwen3.rs` (dense and MoE
paths alike, including the `lm_head` projection) and compiles/tests
clean on a machine with no GPU at all — but `--gpu` has never actually
executed against a real device yet. Issue #61 already confirmed the
underlying `GpuMatmul::matmul_wt` kernel's cuBLAS math is correct in
isolation (`docs/benchmarks/gpu-offload-cuda.md`); this is the next,
separate question.

## Question being answered

1. **Correctness end-to-end, not just the kernel in isolation.** Does
   `quern --model-dir <dir> --gpu ...` produce the *same* tokens as the
   CPU path (`--seed` fixed, greedy decode) for a real Qwen3 checkpoint?
   `Matmul::matmul_wt`'s own unit test
   (`matmul_dispatches_correctly_regardless_of_use_gpu`) only checks a
   single small random matmul in isolation — not a whole forward pass's
   worth of accumulated floating-point differences across many layers.
2. **Is the per-call host↔device transfer actually worth it?** This is
   the open question flagged in issue #77's own body, not assumed
   either way: every `matmul_wt` call here re-uploads its inputs and
   downloads its output, once per layer per token. On a small dense
   model (`Qwen3-0.6B`) the transfer overhead may well dominate and make
   `--gpu` *slower* than CPU — that's a real, useful, negative result if
   so, not a failure of the implementation.
3. **Does throughput improve on a bigger model, where it should matter
   more?** The transfer cost is roughly fixed per call while the matmul
   itself grows with model size — so the crossover point (if any) is
   itself worth measuring, not assumed from the small-model result
   alone.

## How to run this

Same platform as issues #61/#65 (`cloud/runpod/`, the default
qualification platform — see its README):

```bash
cargo build --release --features gpu
./target/release/quern --model-dir models/Qwen3-0.6B --seed 42 --temp 0 --max 64 "prompt" > cpu.out
./target/release/quern --model-dir models/Qwen3-0.6B --seed 42 --temp 0 --max 64 --gpu "prompt" > gpu.out
diff cpu.out gpu.out   # exact token-for-token match expected at --temp 0
```

Per the standing benchmark-quality convention (root README's "Known
limitations and roadmap" section): a throughput number alone isn't
enough even here, even though this is primarily a plumbing/speed
question — run `scripts/qualify.py` against both the `--gpu` and
non-`--gpu` server configurations and confirm they agree, not just that
the server stays up.

**Not yet written:** a script that actually drives this comparison and
records wall-clock decode throughput for both paths on rented hardware.
`cloud/runpod/remote/gpu_matmul_check.sh` (from issue #61) only runs the
bare kernel correctness test, not this.

## Result

_(to fill in once this actually runs)_

- Date:
- Instance:
- Checkpoint(s) tested:
- Token-for-token match at `--temp 0` (CPU vs. `--gpu`): pass/fail
- Throughput: prefill/decode tokens-per-sec, CPU vs. `--gpu`, same
  checkpoint
- Crossover (if any): model size/batch shape where `--gpu` starts
  winning, if it ever does on the checkpoint(s) tested
- Quality: summary of `qualify.py`'s output for both configurations
  (link the raw JSON reports in `raw/`)
- Follow-up: once a real speedup is confirmed, this becomes relevant to
  issue #64 (batching) and issue #65's MoE path (its per-expert matmuls
  are smaller and more numerous than a dense layer's, which may change
  the transfer-cost-vs-compute tradeoff in either direction).
