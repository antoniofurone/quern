# Issue #112: decode only the embedding row actually needed per token

Spotted during the same independent review that led to #106/#111:
`qwen3.rs`'s embedding lookup called `self.tensor("model.embed_tokens.weight")`
to fetch the *entire* embedding matrix (and, for a BF16 model, decode
and cache the whole thing in `safetensors.rs`'s host-RAM cache), then
indexed a single row out of it for the current token. In #103's own
real-hardware profile, this cost ~764-1,244MB/step of BF16->F32
decoding (`embed`'s own `ram_MB`, across the #103/#106 runs) for a
single row's worth of real use — most of a ~1,116ms/step category, on
a model where each row is `d` floats (a few KB), not the full
`vocab_size x d` matrix (over a GB in F32 for this checkpoint).

## The fix

`SafeTensors::get_f32_view`'s F32/BF16 decode logic was factored out
into a shared `decode_bytes` helper, used by both the existing
whole-tensor path and a new `SafeTensors::get_f32_row(name, row,
row_len)`, which computes just that row's own byte window (`start +
row * row_len * elem_size`) instead of the tensor's full range —
zero-copy for F32 (same alignment-check path as the whole-tensor read),
a small decode for BF16 (just that row's bytes, not the whole matrix).

`ModelWeights::get_f32_row` dispatches `Single`/`Sharded` straight to
the matching shard's `get_f32_row`, and — the important part —
`Cached` delegates to `inner.get_f32_row` directly, *bypassing its own
whole-tensor RAM cache entirely*. Caching a single row under the
tensor's own cache key would be actively wrong (a later whole-tensor
read would see a short, wrong-sized "cached" value), and the entire
point of this path is to never decode or hold the rest of the tensor
in the first place. `Quantized` has no narrower path available (it
already dequantizes the whole tensor on every access, an accepted cost
of `--quantize`'s own RAM-saving trade-off — see `quantize`'s own doc
comment) so it just indexes the row out of the existing whole-tensor
view.

`qwen3.rs`'s embedding lookup now calls a new `Qwen3Model::tensor_row`
wrapper instead of `tensor`, for exactly this one call site. Not
applied to `lm_head`: that projection genuinely needs every row to
produce the full logits vector, so there's no analogous shortcut there
(confirmed by this issue's own scope, which excluded it from the
start).

## Verification

- `cargo build` / `--features gpu`: clean.
- `cargo test --bin quern` (138/138, up from 135) and `--features gpu`
  (141/141, up from 138): three new tests. `SafeTensors`-level:
  `get_f32_row_matches_the_corresponding_slice_of_get_f32_view_for_f32_and_bf16`
  (both dtypes, every row, against the existing whole-tensor decode as
  ground truth) and `get_f32_row_rejects_an_out_of_range_row`.
  `ModelWeights`-level: `model_weights_get_f32_row_bypasses_the_ram_cache_entirely`
  — asserts `ram_cache_stats()` stays `(0, 0, 0)` across two row reads,
  then that an ordinary whole-tensor read afterwards still works and
  registers a normal, single miss (the bypass doesn't leave the cache
  in a broken state for other tensors/callers).
- `cargo clippy --all-targets` (both configs): while refactoring the
  shared decode helper, fixed 2 pre-existing `manual_is_multiple_of`
  lints in the same lines being moved (trivial, same-behavior
  mechanical fix, in scope since this patch already touched that exact
  code) — new baseline is **18 warnings, one better** than the
  previous 19, not just unchanged.
- `cargo build --release` + the full real-model battery (`--ignored
  --test-threads=1`): 7/7, including the Qwen3-specific
  `incremental_forward_matches_single_pass_forward` and
  `batched_forward_matches_sequential_forward_per_item` tests, both of
  which exercise the embedding lookup this issue changed, against real
  downloaded Qwen3/Gemma/Llama/Qwen2 checkpoints.

## Real-hardware re-profile

Not run as part of this change. The independent review's own estimate
for this fix in isolation was modest (~1.1-1.14x) — #106's own
real-hardware run already measured `embed`'s remaining per-step cost
at ~630ms out of a 3,028ms step (see `gpu-cache-hit-skips-ram-decode.md`'s
own byte-proportional breakdown), so this fix's expected effect is
largely implied by that run's own numbers rather than needing a
dedicated cloud run to re-confirm from scratch. A future profiling run
against this branch (or anything built on top of it) will show it
directly: `embed`'s own `ram_miss`/`ram_MB` should drop to just the
genuine per-row bytes (a few KB/step) instead of the whole matrix.
