#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_mxfp4_native_kernel_ab_4090_qualification.sh over SSH).
#
# Issue #134 point 3 step 2's second half, per the user's own order:
# "poi A/B sulla stessa 4090 con VRAM, miss e throughput" -- the
# numeric correctness half already passed (commit dd6d584, run on an
# H100 since no 4090 capacity was available for that step; the user
# approved substituting GPUs there specifically because it didn't
# measure VRAM). This one needs the actual RTX 4090 target hardware,
# since the whole point of MXFP4 is whether the 20B model's experts
# fit in 24GB without eviction -- a result from an 80GB H100 would
# tell us nothing about that.
#
# Same real openai/gpt-oss-20b checkpoint, same pod, same build, two
# variants back-to-back in alternating order (OLD,NEW,NEW,OLD -- same
# ordering-bias control as the earlier BF16-native A/B, round 2):
#   - OLD: QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL unset -- every MXFP4
#     expert is decoded to f32 on a cache miss and cached in the
#     *shared* f32 weight cache (`cached_upload`) -- no VRAM-residency
#     benefit, this is the reference path already validated end to
#     end (commits 2523db5/795c048).
#   - NEW: QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL=1 -- every MXFP4 expert's
#     raw packed bytes are cached as-is (`cached_upload_mxfp4`, ~1/8
#     the size of the f32 cache's own per-expert footprint) and widened
#     to BF16 bits on the device only transiently, at GEMM time. Still
#     a widen-then-GEMM kernel, not a matmul running directly on the
#     packed 4-bit blocks -- what this A/B can show is whether
#     *caching* the compressed bytes (instead of a decoded f32 copy)
#     keeps the real checkpoint's experts resident in 24GB, not
#     whether the compute itself runs in a lower-precision format.
#
# `cached_upload`/`cached_upload_mxfp4` (src/gpu.rs) both increment
# the exact same shared cache_hits/cache_misses/cache_miss_bytes
# atomics -- so the existing gpu_cache_hits/misses/miss_bytes fields
# this script's analyzer already parses are directly comparable
# between OLD and NEW without any new instrumentation. VRAM is
# measured the same way gpu_lm_head_check_qwen2_llama.sh's own
# `run_with_vram` does: a background `nvidia-smi` sampler polling
# `memory.used` once a second for the run's duration, peak value
# reported afterwards (the quern process itself frees all VRAM on
# exit, so there is no "after" snapshot to read -- it has to be
# sampled live).
#
# User review (2027-01-02) added two more safeguards before this run,
# on top of the fallback-warning grep the numeric-correctness step
# already had:
#   1. A *positive* counter of successful kernel calls
#      (`gpu_mxfp4_native_kernel_calls`, printed by
#      analyze_gpt_oss_breakdown.py) -- the warning's absence alone
#      doesn't rule out every silent fallback (e.g.
#      `matmul_wt_batched_cached_mxfp4_native` bowing out to `None`
#      produces no warning either, since that's a normal "doesn't
#      apply here" path). A NEW rep where this stays 0 means the
#      kernel path never actually ran, whatever the rest of the log
#      says.
#   2. MXFP4-specific cold/eviction classification (`MoeKeyDiag`, now
#      checking the *MXFP4* cache's own residency via
#      `gpu_cache_contains_mxfp4` instead of being skipped entirely
#      for MXFP4 experts) -- the aggregate gpu_cache_hits/misses alone
#      can't show whether experts stay resident once loaded; the
#      eviction count specifically can.
set -euo pipefail

BRANCH="${1:?usage: gpt_oss_mxfp4_native_kernel_ab_4090.sh <branch-or-commit>}"
MXFP4_REPO="openai/gpt-oss-20b"
MXFP4_DIR="$HOME/models/$(basename "$MXFP4_REPO")"
RESULT_FILE="$HOME/quern-gpt-oss-mxfp4-native-kernel-ab-result.txt"
PROMPT="Tell me a short fact about the planet Mars."
MAX_TOKENS=80

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== gpt-oss MXFP4-native-kernel A/B (VRAM, cache miss, throughput): branch=$BRANCH =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
  echo "== free -h =="
  free -h
  echo "== df -h \$HOME =="
  df -h "$HOME"
} | tee "$RESULT_FILE"

echo "== Checking for cuBLAS runtime (matches quern's pinned cuda-12000 feature) ==" | tee -a "$RESULT_FILE"
if ldconfig -p | grep -q libcublas.so; then
  echo "libcublas.so already present -- skipping install" | tee -a "$RESULT_FILE"
else
  distro_codename="$(. /etc/os-release && echo "${VERSION_ID}" | tr -d '.')"
  KEYRING_DEB="cuda-keyring_1.1-1_all.deb"
  curl -fsSL -o "/tmp/$KEYRING_DEB" \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${distro_codename}/x86_64/$KEYRING_DEB"
  sudo rm -f /etc/apt/sources.list.d/cuda*.list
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

echo "== Downloading $MXFP4_REPO (real MXFP4 checkpoint) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MXFP4_REPO" --out "$MXFP4_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

QUERN_BIN="$HOME/quern/target/release/quern"

# $1: rep index, $2: variant (old/new). Writes $LOG_FILE/$MEM_LOG as
# globals for the caller to inspect afterwards.
run_one() {
  local rep="$1" variant="$2"
  local native_env=""
  [[ "$variant" == "new" ]] && native_env="QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL=1"
  LOG_FILE="$HOME/quern-mxfp4-ab-rep$rep-$variant.log"
  MEM_LOG="$HOME/quern-mxfp4-ab-rep$rep-$variant-vram.csv"
  echo "" | tee -a "$RESULT_FILE"
  echo "-- rep $rep: variant=$variant ($MAX_TOKENS tokens, --gpu, RUST_LOG=debug) --" | tee -a "$RESULT_FILE"
  (
    echo "timestamp,memory.used_mib,memory.total_mib,utilization.gpu_pct"
    while true; do
      echo "$(date -u +%FT%T.%3NZ),$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"
      sleep 1
    done
  ) >"$MEM_LOG" 2>&1 &
  local sampler_pid=$!
  disown "$sampler_pid" 2>/dev/null || true
  set +e
  env QUERN_LOG_FORMAT=json RUST_LOG=debug QUERN_GPT_OSS_MOE_KEY_DIAG=1 $native_env \
    "$QUERN_BIN" --model-dir "$MXFP4_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --gpu "$PROMPT" \
    </dev/null >"$LOG_FILE" 2>&1
  local exit_code=$?
  set -e
  kill "$sampler_pid" 2>/dev/null || true
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  if grep -q "falling back to the existing int8/bf16/f32 path" "$LOG_FILE"; then
    echo "!! variant=$variant: fallback warning seen in log -- the MXFP4-native kernel did NOT run for at least one call" | tee -a "$RESULT_FILE"
  fi
  grep '"generation complete"' "$LOG_FILE" | tail -1 | tee -a "$RESULT_FILE" || echo "(no 'generation complete' line found)" | tee -a "$RESULT_FILE"
  python3 "$HOME/quern/cloud/runpod/remote/analyze_gpt_oss_breakdown.py" "$LOG_FILE" 2>&1 \
    | grep -E "GPU weight cache|No GPU cache stats|MXFP4-native kernel calls|MoE GPU-cache-miss classification|cold=|cross_layout=|eviction=" \
    | tee -a "$RESULT_FILE" || true
  echo "peak VRAM used (MiB): $(awk -F, 'NR>1{print $2}' "$MEM_LOG" | sort -n | tail -1)" | tee -a "$RESULT_FILE"
  if [[ "$exit_code" -ne 0 ]]; then
    echo "== RESULT_MARKER exit=$exit_code (rep $rep, variant=$variant failed -- see log above) ==" | tee -a "$RESULT_FILE"
    exit "$exit_code"
  fi
}

run_one 0 old
run_one 1 new
run_one 2 new
run_one 3 old

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
exit 0
