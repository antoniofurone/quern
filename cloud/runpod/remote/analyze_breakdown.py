import re, sys

# The plain-text generated tokens (stdout) and the JSON trace lines
# (stderr) land in the same file with no newline guaranteed between
# them (see docs/benchmarks/moe-single-token-batched-gemm.md's own
# finding on this) -- parsing each line as one JSON object is not
# reliable. Instead: find every occurrence of the breakdown message,
# then pull each named field by regex out of a bounded window right
# after it, tolerant of whatever text (JSON or stray generated tokens)
# surrounds that window.
log_path = sys.argv[1]
with open(log_path, "r", errors="replace") as f:
    text = f.read()

# Every field the current `forward_batch breakdown` line can carry.
# Two different kinds, not interchangeable when turning them into a
# per-step number:
#  - *_ms (embed/attn/moe/lm_head) and the per-category *_gpu_miss(
#    _bytes)/*_ram_miss(_bytes) fields are already this one call's own
#    numbers (the Rust side resets/accumulates them fresh inside each
#    `forward_batch` call) -- read directly, no diffing.
#  - gpu_cache_*/ram_cache_*/gpu_*_ns/ram_*_ns are cumulative *process-
#    wide* counters (same contract as `gpu_cache_stats`/
#    `ram_cache_stats`/`*_timing_stats`'s own doc comments) -- a given
#    step's own share is this record's value minus the *previous*
#    record's (prefill counts as step 0's "previous").
PER_CALL_FIELDS = [
    "total_tn", "embed_ms", "attn_ms", "moe_ms", "lm_head_ms",
    "embed_gpu_miss", "embed_gpu_miss_bytes", "embed_ram_miss", "embed_ram_miss_bytes",
    "attn_gpu_miss", "attn_gpu_miss_bytes", "attn_ram_miss", "attn_ram_miss_bytes",
    "mlp_norm_gpu_miss", "mlp_norm_gpu_miss_bytes", "mlp_norm_ram_miss", "mlp_norm_ram_miss_bytes",
    "router_gpu_miss", "router_gpu_miss_bytes", "router_ram_miss", "router_ram_miss_bytes",
    "experts_gpu_miss", "experts_gpu_miss_bytes", "experts_ram_miss", "experts_ram_miss_bytes",
    "lm_head_gpu_miss", "lm_head_gpu_miss_bytes", "lm_head_ram_miss", "lm_head_ram_miss_bytes",
]
CUMULATIVE_FIELDS = [
    "gpu_cache_hits", "gpu_cache_misses", "gpu_cache_miss_bytes",
    "ram_cache_hits", "ram_cache_misses", "ram_cache_miss_bytes",
    "gpu_upload_ns", "gpu_gemm_ns", "gpu_dtoh_ns", "gpu_convert_ns", "gpu_prep_ns",
    "ram_decode_ns", "ram_lock_ns",
]
FIELD_RE = {name: re.compile(rf'"{name}":(-?[\d.]+)') for name in PER_CALL_FIELDS + CUMULATIVE_FIELDS}
WINDOW = 1200

records = []
for m in re.finditer(r'"message":"forward_batch breakdown"', text):
    window = text[m.end():m.end() + WINDOW]
    fields = {}
    for name, rx in FIELD_RE.items():
        fm = rx.search(window)
        if fm:
            val = fm.group(1)
            fields[name] = float(val) if "." in val else int(val)
    if "total_tn" in fields and "attn_ms" in fields and "moe_ms" in fields:
        records.append(fields)

if not records:
    print("No 'forward_batch breakdown' lines found -- nothing to report.")
    sys.exit(0)

# First record is the prompt's own prefill (total_tn > 1); every one
# after it is a single-token decode step (total_tn == 1) -- same
# convention as the existing step_ms summary in other scripts.
prefill, decode = records[0], records[1:]
if not decode:
    print("Only a prefill record found -- no decode steps to report.")
    sys.exit(0)

n = len(decode)


def cumulative_delta(rec, prev, name):
    if name in rec and name in prev:
        return rec[name] - prev[name]
    return None


# Per-step table: one row per decode step, with the per-call fields
# read directly and the cumulative fields diffed against the previous
# record (prefill for step 1). Printed for every step, not just an
# aggregate -- directly answering "tempi e miss per singolo step, dopo
# il warm-up, oltre ai cumulativi".
print(f"n={n} decode steps")
print("")
header = ("step", "attn_ms", "moe_ms", "embed_ms", "lm_head_ms", "gpu_gemm_ns", "gpu_dtoh_ns", "ram_decode_ns", "ram_lock_ns", "gpu_miss", "ram_miss")
print("  ".join(f"{h:>12}" for h in header))
prev = prefill
for i, rec in enumerate(decode, start=1):
    gpu_gemm_d = cumulative_delta(rec, prev, "gpu_gemm_ns")
    gpu_dtoh_d = cumulative_delta(rec, prev, "gpu_dtoh_ns")
    ram_decode_d = cumulative_delta(rec, prev, "ram_decode_ns")
    ram_lock_d = cumulative_delta(rec, prev, "ram_lock_ns")
    gpu_miss_d = cumulative_delta(rec, prev, "gpu_cache_misses")
    ram_miss_d = cumulative_delta(rec, prev, "ram_cache_misses")
    row = (
        i, f'{rec["attn_ms"]:.2f}', f'{rec["moe_ms"]:.2f}', f'{rec["embed_ms"]:.3f}', f'{rec["lm_head_ms"]:.2f}',
        gpu_gemm_d if gpu_gemm_d is not None else "-",
        gpu_dtoh_d if gpu_dtoh_d is not None else "-",
        ram_decode_d if ram_decode_d is not None else "-",
        ram_lock_d if ram_lock_d is not None else "-",
        gpu_miss_d if gpu_miss_d is not None else "-",
        ram_miss_d if ram_miss_d is not None else "-",
    )
    print("  ".join(f"{str(v):>12}" for v in row))
    prev = rec
print("")

# Steady-state aggregate: the first few decode steps after prefill are
# a known cold-cache outlier (see moe-single-token-batched-gemm.md's
# own ~150s-vs-~8s first-batch finding) -- averaging those in would
# skew the "typical step" number this issue actually wants. Skip up to
# 3 steps (or fewer if the run is short) as warm-up, same as "dopo il
# warm-up" asks for.
warmup = min(3, max(0, n - 1))
steady = decode[warmup:]
if not steady:
    steady = decode
m = len(steady)
avg_attn = sum(r["attn_ms"] for r in steady) / m
avg_moe = sum(r["moe_ms"] for r in steady) / m
avg_embed = sum(r["embed_ms"] for r in steady) / m
avg_lm_head = sum(r["lm_head_ms"] for r in steady) / m
total_ms = avg_attn + avg_moe + avg_embed + avg_lm_head
print(f"Steady-state average over the last {m} of {n} decode steps (first {warmup} skipped as cold-cache warm-up):")
print(f"  embed_ms={avg_embed:.3f}  attn_ms={avg_attn:.2f}  moe_ms={avg_moe:.2f}  lm_head_ms={avg_lm_head:.2f}  (sum={total_ms:.2f})")
if total_ms > 0:
    print(f"  share: embed={100*avg_embed/total_ms:.1f}%  attn={100*avg_attn/total_ms:.1f}%  moe={100*avg_moe/total_ms:.1f}%  lm_head={100*avg_lm_head/total_ms:.1f}%")

# Per-category miss/byte breakdown (embedding, attention, router,
# experts, lm_head) over the same steady-state window -- directly
# answering "miss e byte per categoria: embedding, esperti e lm_head"
# (attention/router added too since the snapshot machinery already
# separates them at no extra cost).
print("")
print(f"Per-category cache misses, summed over the same {m} steady-state steps:")
print(f'{"category":>10}  {"gpu_miss":>10}  {"gpu_MB":>10}  {"ram_miss":>10}  {"ram_MB":>10}')
for cat in ("embed", "attn", "mlp_norm", "router", "experts", "lm_head"):
    gm = sum(r.get(f"{cat}_gpu_miss", 0) for r in steady)
    gb = sum(r.get(f"{cat}_gpu_miss_bytes", 0) for r in steady)
    rm = sum(r.get(f"{cat}_ram_miss", 0) for r in steady)
    rb = sum(r.get(f"{cat}_ram_miss_bytes", 0) for r in steady)
    print(f"{cat:>10}  {gm:>10}  {gb/1e6:>10.1f}  {rm:>10}  {rb/1e6:>10.1f}")

# GPU-side upload/gemm/dtoh/convert/prep split (see `GpuMatmul`'s own
# doc comment on `gemm_ns`/`dtoh_ns`: cuBLAS dispatches asynchronously,
# so `gemm_ns` mostly measures *launch* overhead and the actual device
# compute time is folded into `dtoh_ns`, which must wait for the kernel
# -- reported as measured, not relabeled to look like a clean split of
# real compute time it isn't). `prep_ns` (issue #134) times the
# caller's own `bf16_w`/`int8_w` closure on a genuine cache miss --
# near-zero for Qwen3's own zero-copy closures, but see `prep_ns`'s own
# doc comment in `gpu.rs` for why it was added (gpt-oss's fused-tensor
# closures do real CPU work there). The "share" below is a share of
# these 5 measured timers only, NOT of real wall-clock `moe_ms` (or
# whichever category); they can legitimately sum to much less than that
# -- compare each against `moe_ms`'s own average above too.
if "gpu_upload_ns" in decode[-1] and "gpu_upload_ns" in prefill:
    steady_prev = decode[warmup - 1] if warmup > 0 else prefill
    upload_ns = decode[-1]["gpu_upload_ns"] - steady_prev["gpu_upload_ns"]
    gemm_ns = decode[-1]["gpu_gemm_ns"] - steady_prev["gpu_gemm_ns"]
    dtoh_ns = decode[-1]["gpu_dtoh_ns"] - steady_prev["gpu_dtoh_ns"]
    convert_ns = decode[-1].get("gpu_convert_ns", 0) - steady_prev.get("gpu_convert_ns", 0)
    prep_ns = decode[-1].get("gpu_prep_ns", 0) - steady_prev.get("gpu_prep_ns", 0)
    total_ns = upload_ns + gemm_ns + dtoh_ns + convert_ns + prep_ns
    print("")
    print(f"GPU time split over the {m} steady-state steps, share of these 5 measured timers only -- see comment above (upload_ns is cache-miss uploads only; gemm_ns is launch overhead, not kernel time; convert_ns is the BF16->F32 widen kernel; prep_ns is the caller's closure on a miss):")
    print(f"  upload={upload_ns/1e6:.2f}ms  gemm={gemm_ns/1e6:.2f}ms  convert={convert_ns/1e6:.2f}ms  dtoh(includes device compute)={dtoh_ns/1e6:.2f}ms  prep={prep_ns/1e6:.2f}ms  (sum={total_ns/1e6:.2f}ms)")
    if total_ns > 0:
        print(f"  share of measured: upload={100*upload_ns/total_ns:.1f}%  gemm={100*gemm_ns/total_ns:.1f}%  convert={100*convert_ns/total_ns:.1f}%  dtoh={100*dtoh_ns/total_ns:.1f}%  prep={100*prep_ns/total_ns:.1f}%")

if "ram_decode_ns" in decode[-1] and "ram_decode_ns" in prefill:
    steady_prev = decode[warmup - 1] if warmup > 0 else prefill
    decode_ns = decode[-1]["ram_decode_ns"] - steady_prev["ram_decode_ns"]
    lock_ns = decode[-1]["ram_lock_ns"] - steady_prev["ram_lock_ns"]
    print("")
    print(f"Host-RAM decode-cache time split over the {m} steady-state steps (decode_ns is BF16->F32 conversion on a miss; lock_ns is every Mutex acquisition on this cache, hit or miss, including the O(n) LRU-eviction scan):")
    print(f"  decode={decode_ns/1e6:.2f}ms  lock={lock_ns/1e6:.2f}ms")

if "gpu_cache_hits" in decode[-1] and "gpu_cache_hits" in prefill:
    hits = decode[-1]["gpu_cache_hits"] - prefill["gpu_cache_hits"]
    misses = decode[-1]["gpu_cache_misses"] - prefill["gpu_cache_misses"]
    miss_bytes = decode[-1]["gpu_cache_miss_bytes"] - prefill["gpu_cache_miss_bytes"]
    total = hits + misses
    hit_rate = 100 * hits / total if total else float("nan")
    print("")
    print(f"GPU weight cache over all {n} decode steps (cumulative, not just steady-state): hits={hits} misses={misses} hit_rate={hit_rate:.1f}% miss_bytes={miss_bytes} ({miss_bytes / 1e6:.1f} MB decoded+uploaded on misses)")
else:
    print("No GPU cache stats in the log (not built with --features gpu, or GPU inactive).")
