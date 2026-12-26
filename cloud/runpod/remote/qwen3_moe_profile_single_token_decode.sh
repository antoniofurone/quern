#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_moe_profile_single_token_decode_qualification.sh over SSH).
# Issue #103: instrument the single-request GPU decode path instead of
# guessing at its ~13,700x gap from theoretical peak a third time (see
# docs/benchmarks/moe-single-token-batched-gemm.md for where that figure
# came from, and #90 for the same methodology on a different case).
#
# A single unbatched `quern --gpu` generation against the real
# `Qwen3-30B-A3B` checkpoint, with RUST_LOG=debug, parsing the new
# `forward_batch breakdown` log line (attn_ms/moe_ms per decode step,
# plus the GPU weight cache's cumulative hit/miss/miss_bytes counters)
# this issue's own PR adds.
set -euo pipefail

BRANCH="${1:?usage: qwen3_moe_profile_single_token_decode.sh <branch-or-commit> [hf-repo] [max-tokens]}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
RESULT_FILE="$HOME/quern-moe-profile-result.txt"
LOG_FILE="$HOME/quern-moe-profile-run.log"
# 20 by default (unchanged from before this became overridable) -- a
# longer run gives the steady-state average (see the warm-up skip
# below) more steps to average over, and exercises a longer-growing
# KV cache, at the cost of a longer/costlier cloud run.
MAX_TOKENS="${3:-20}"
PROMPT="Tell me a short fact about the planet Mars."
# See docs/benchmarks/moe-single-token-batched-gemm.md's "A real problem
# found and fixed along the way": the default 50% budget reproducibly
# OOM-kills while loading this ~57GB checkpoint under RunPod's
# tighter-than-nominal cgroup limits; 20% loads reliably on the same pods.
MAX_RAM_PCT=20

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
} | tee "$RESULT_FILE"

echo "== Checking for cuBLAS runtime (matches quern's pinned cuda-12000 feature) ==" | tee -a "$RESULT_FILE"
if ldconfig -p | grep -q libcublas.so; then
  echo "libcublas.so already present -- skipping install" | tee -a "$RESULT_FILE"
else
  distro_codename="$(. /etc/os-release && echo "${VERSION_ID}" | tr -d '.')"
  KEYRING_DEB="cuda-keyring_1.1-1_all.deb"
  curl -fsSL -o "/tmp/$KEYRING_DEB" \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${distro_codename}/x86_64/$KEYRING_DEB"
  sudo dpkg -i "/tmp/$KEYRING_DEB"
  sudo apt-get update -qq
  sudo apt-get install -y -qq cuda-libraries-12-0 2>&1 | tail -20
fi

echo "== Installing Rust (rustup, stable) ==" | tee -a "$RESULT_FILE"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
source "$HOME/.cargo/env"
rustc --version | tee -a "$RESULT_FILE"

command -v python3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3; }

echo "== Cloning quern @ $BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern"
(cd "$HOME/quern" && git rev-parse HEAD) | tee -a "$RESULT_FILE"

echo "== cargo build --release --features gpu ==" | tee -a "$RESULT_FILE"
set +e
(cd "$HOME/quern" && cargo build --release --features gpu) 2>&1 | tail -20 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi

echo "== Downloading $MODEL_REPO (sharded, ~61GB) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== Generation ($MAX_TOKENS tokens, RUST_LOG=debug) ==" | tee -a "$RESULT_FILE"
set +e
QUERN_LOG_FORMAT=json RUST_LOG=debug "$HOME/quern/target/release/quern" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --max-ram-pct "$MAX_RAM_PCT" --gpu "$PROMPT" \
  </dev/null >"$LOG_FILE" 2>&1
RUN_EXIT=$?
set -e
if [[ "$RUN_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$RUN_EXIT (generation failed -- see $LOG_FILE) ==" | tee -a "$RESULT_FILE"
  tail -40 "$LOG_FILE" | tee -a "$RESULT_FILE"
  exit "$RUN_EXIT"
fi
echo "== Generated text ==" | tee -a "$RESULT_FILE"
grep -v '"message":"forward' "$LOG_FILE" | tail -5 | tee -a "$RESULT_FILE"

echo "== Per-decode-step breakdown (prefill excluded) ==" | tee -a "$RESULT_FILE"
python3 - "$LOG_FILE" <<'PYEOF' | tee -a "$RESULT_FILE"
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
    "gpu_upload_ns", "gpu_gemm_ns", "gpu_dtoh_ns",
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

# GPU-side upload/gemm/dtoh split (see `GpuMatmul`'s own doc comment on
# `gemm_ns`/`dtoh_ns`: cuBLAS dispatches asynchronously, so `gemm_ns`
# mostly measures *launch* overhead and the actual device compute time
# is folded into `dtoh_ns`, which must wait for the kernel -- reported
# as measured, not relabeled to look like a clean 3-way split of real
# compute time it isn't).
if "gpu_upload_ns" in decode[-1] and "gpu_upload_ns" in prefill:
    steady_prev = decode[warmup - 1] if warmup > 0 else prefill
    upload_ns = decode[-1]["gpu_upload_ns"] - steady_prev["gpu_upload_ns"]
    gemm_ns = decode[-1]["gpu_gemm_ns"] - steady_prev["gpu_gemm_ns"]
    dtoh_ns = decode[-1]["gpu_dtoh_ns"] - steady_prev["gpu_dtoh_ns"]
    total_ns = upload_ns + gemm_ns + dtoh_ns
    print("")
    print(f"GPU time split over the {m} steady-state steps (upload_ns is cache-miss uploads only; gemm_ns is launch overhead, not kernel time -- see comment above):")
    print(f"  upload={upload_ns/1e6:.2f}ms  gemm={gemm_ns/1e6:.2f}ms  dtoh(includes device compute)={dtoh_ns/1e6:.2f}ms")
    if total_ns > 0:
        print(f"  share: upload={100*upload_ns/total_ns:.1f}%  gemm={100*gemm_ns/total_ns:.1f}%  dtoh={100*dtoh_ns/total_ns:.1f}%")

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
PYEOF

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
exit 0
