#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_nsys_profile_qualification.sh over SSH).
# Issue #134's performance follow-up, step 1 of a 3-step plan agreed
# before touching anything on the upload side: the cumulative
# upload_ns/gemm_ns/dtoh_ns/convert_ns/prep_ns counters
# (gpt_oss_profile_single_token_decode.sh's own analyzer) already showed
# that, even with zero eviction (80GB H100, moe_eviction_misses=0%),
# dtoh_ns -- which folds in real device compute time because cuBLAS
# dispatches asynchronously on the same stream -- was still 51.5% of the
# measured GPU time, i.e. a real cost that persists on a fully warm
# cache, not just a cache-miss upload problem. Those atomic counters
# can't tell *why*: real cuBLAS kernel time vs. allocation
# (cudaMalloc/cudaFree) vs. many small per-call memcpys vs. stream
# syncs. Nsight Systems' CLI (`nsys`) can, from its own CUDA API/kernel/
# memcpy trace, with no code changes to `quern` itself.
set -euo pipefail

BRANCH="${1:?usage: gpt_oss_nsys_profile.sh <branch-or-commit> [hf-repo] [max-tokens] [0|1]}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
# 40, not the 20-30 other gpt-oss scripts default to -- past the first
# ~20 steps, most decode steps already show gpu_miss=0 in the existing
# per-step breakdown (see docs/models/gpt-oss.md's round-6 numbers), so
# a longer run gives `nsys`'s own aggregate stats a steady-state-
# dominated sample instead of a cold-miss-dominated one.
MAX_TOKENS="${3:-40}"
# 4th arg: "1" exercises issue #134's direct-BF16 GEMM path
# (QUERN_GPT_OSS_BF16_NATIVE_GEMM) instead of the original widen-based
# one -- "0" (default) keeps this script's original baseline trace
# reproducible on its own.
BF16_NATIVE="${4:-0}"
RESULT_FILE="$HOME/quern-gpt-oss-nsys-result.txt"
PROMPT="Tell me a short fact about the planet Mars."
NSYS_REP="$HOME/quern-gpt-oss-nsys.nsys-rep"

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== Nsight Systems profile: $MODEL_REPO @ branch $BRANCH, max_tokens=$MAX_TOKENS =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
  echo "== free -h =="
  free -h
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

echo "== Checking for libnvToolsExt (NVTX, issue #134's prefill/decode range markers) ==" | tee -a "$RESULT_FILE"
if ldconfig -p | grep -q libnvToolsExt.so; then
  echo "libnvToolsExt.so already present -- skipping install" | tee -a "$RESULT_FILE"
else
  # Not bundled in cuda-libraries-12-0 -- its own package
  # (cuda-nvtx-12-0), same CUDA apt repo the cublas keyring above
  # already added.
  sudo apt-get install -y -qq cuda-nvtx-12-0 2>&1 | tail -20
fi

echo "== Installing Nsight Systems CLI ==" | tee -a "$RESULT_FILE"
if command -v nsys >/dev/null 2>&1; then
  echo "nsys already present: $(nsys --version 2>&1 | head -1)" | tee -a "$RESULT_FILE"
else
  # The NVIDIA CUDA apt repo (keyring installed above, or already present
  # if libcublas was too) ships Nsight Systems under a version-qualified
  # package name that changes release to release, e.g.
  # "nsight-systems-2024.5.1" -- list whatever it actually offers rather
  # than hardcoding one. Must match a *numeric* version right after the
  # dash (`grep -E '^nsight-systems-[0-9]'`): a first real attempt
  # (2027-01-02, this same H100 class) picked "nsight-systems-target"
  # instead, a stale, differently-versioned (2022.4.2) package that
  # ships from Ubuntu's own default repo (not the CUDA one just added)
  # and conflicts with this image's already-installed driver packages
  # (dpkg error on libnvidia-compute-580/nvidia-persistenced) -- plain
  # alphabetic `sort -V` ranks "target" after any digit, so an unanchored
  # search picked it over every real numbered release.
  sudo apt-get update -qq || true
  PKG="$(apt-cache pkgnames 2>/dev/null | grep -E '^nsight-systems-[0-9]' | sort -V | tail -1)"
  if [[ -n "$PKG" ]]; then
    echo "Installing $PKG" | tee -a "$RESULT_FILE"
    sudo apt-get install -y -qq "$PKG" 2>&1 | tail -30
  else
    echo "No versioned nsight-systems-<digit>* package found -- trying cuda-nsight-systems-12-0" | tee -a "$RESULT_FILE"
    sudo apt-get install -y -qq cuda-nsight-systems-12-0 2>&1 | tail -30
  fi
fi
NSYS_BIN="$(command -v nsys || true)"
if [[ -z "$NSYS_BIN" ]]; then
  # Installed `nsys` binaries sometimes land outside `$PATH` (under
  # /opt/nvidia/nsight-systems-<version>/bin/nsys) without a symlink.
  NSYS_BIN="$(find /opt/nvidia -maxdepth 4 -name nsys -type f 2>/dev/null | head -1)"
fi
if [[ -z "$NSYS_BIN" ]]; then
  echo "== RESULT_MARKER exit=1 (nsys not found after install attempt) ==" | tee -a "$RESULT_FILE"
  exit 1
fi
echo "Using nsys at: $NSYS_BIN" | tee -a "$RESULT_FILE"
"$NSYS_BIN" --version 2>&1 | tee -a "$RESULT_FILE"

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

echo "== Downloading $MODEL_REPO (sharded, ~38GB) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

NATIVE_ENV=""
if [[ "$BF16_NATIVE" == "1" ]]; then
  NATIVE_ENV="QUERN_GPT_OSS_BF16_NATIVE_GEMM=1"
fi
echo "== Profiling under nsys ($MAX_TOKENS tokens, --gpu, --trace=cuda,nvtx, bf16_native=$BF16_NATIVE) ==" | tee -a "$RESULT_FILE"
set +e
# QUERN_NVTX=1: wraps each `forward_batch` call in an NVTX range named
# "gpt_oss.prefill" or "gpt_oss.decode" (see `gpu::nvtx_range`'s own
# doc comment) -- this is issue #134's replacement for the earlier
# `nsys profile --delay=3.5` approach (an arbitrary guess at when
# decode starts that doesn't adapt to a different prompt/token count):
# `--trace=cuda,nvtx` puts those ranges in the same trace as the CUDA
# API/kernel/memcpy events, so `nvtx_sum`/`nvtx_gpu_proj_trace` below
# can attribute kernel time to "prefill" vs "decode" directly from the
# trace instead of a time cutoff guessed from outside it. $NATIVE_ENV
# is empty (no-op) unless BF16_NATIVE=1.
env RUST_LOG=debug QUERN_LOG_FORMAT=json QUERN_NVTX=1 $NATIVE_ENV "$NSYS_BIN" profile \
  --trace=cuda,nvtx \
  --force-overwrite=true \
  --output="$NSYS_REP" \
  -- "$HOME/quern/target/release/quern" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --gpu "$PROMPT" \
  </dev/null >"$HOME/quern-gpt-oss-nsys-run.log" 2>&1
RUN_EXIT=$?
set -e
if [[ "$RUN_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$RUN_EXIT (nsys profile run failed -- see quern-gpt-oss-nsys-run.log) ==" | tee -a "$RESULT_FILE"
  tail -40 "$HOME/quern-gpt-oss-nsys-run.log" | tee -a "$RESULT_FILE"
  exit "$RUN_EXIT"
fi
echo "== Generated text ==" | tee -a "$RESULT_FILE"
grep -v '"message":"forward\|"message":"gpt-oss forward' "$HOME/quern-gpt-oss-nsys-run.log" | tail -5 | tee -a "$RESULT_FILE"

# No `--output`: that flag makes `nsys stats` write each report to its
# own file instead of the console, which the first attempt's log showed
# (2027-01-02: "Processing [...] to [...stats_cuda_api_sum.txt]...
# PROCESSED", nothing printed) -- plain stdout, captured by `tee` like
# everything else here, is simpler than downloading four more files.
# `--force-export=true` on every call, not just the first: the cached
# SQLite export from the first call was rejected by the second
# ("File is older than input file" -- same real run, harmless but
# exit-code-fatal under this script's own `set -e`) without it.
echo "== nsys stats: CUDA API summary (cudaMalloc/cudaFree/cudaMemcpyAsync/cudaLaunchKernel/... call counts + total/avg time) ==" | tee -a "$RESULT_FILE"
"$NSYS_BIN" stats --report cuda_api_sum --format table --force-export=true "$NSYS_REP" 2>&1 | tee -a "$RESULT_FILE"

echo "== nsys stats: GPU kernel summary (real device-side execution time per kernel, incl. cuBLAS sgemm + our own bf16/int8 widen kernels) ==" | tee -a "$RESULT_FILE"
"$NSYS_BIN" stats --report cuda_gpu_kern_sum --format table --force-export=true "$NSYS_REP" 2>&1 | tee -a "$RESULT_FILE"

echo "== nsys stats: GPU memory-copy time summary (H2D vs D2H, count + total/avg time) ==" | tee -a "$RESULT_FILE"
"$NSYS_BIN" stats --report cuda_gpu_mem_time_sum --format table --force-export=true "$NSYS_REP" 2>&1 | tee -a "$RESULT_FILE"

echo "== nsys stats: GPU memory-copy size summary (bytes moved per copy kind) ==" | tee -a "$RESULT_FILE"
"$NSYS_BIN" stats --report cuda_gpu_mem_size_sum --format table --force-export=true "$NSYS_REP" 2>&1 | tee -a "$RESULT_FILE"

echo "== nsys stats: NVTX range summary (total time per 'gpt_oss.prefill'/'gpt_oss.decode' range, issue #134) ==" | tee -a "$RESULT_FILE"
"$NSYS_BIN" stats --report nvtx_sum --format table --force-export=true "$NSYS_REP" 2>&1 | tee -a "$RESULT_FILE"

echo "== nsys stats: GPU work projected onto NVTX ranges (which kernels/memcpys actually ran inside 'gpt_oss.prefill' vs 'gpt_oss.decode' -- replaces the earlier fixed --delay approach) ==" | tee -a "$RESULT_FILE"
"$NSYS_BIN" stats --report nvtx_gpu_proj_trace --format table --force-export=true "$NSYS_REP" 2>&1 | tee -a "$RESULT_FILE" || echo "(nvtx_gpu_proj_trace unavailable on this nsys version -- nvtx_sum above still separates prefill/decode wall time)" | tee -a "$RESULT_FILE"

echo "== Per-decode-step breakdown (same analyzer as the existing profiling script, for cross-reference against the nsys aggregates above) ==" | tee -a "$RESULT_FILE"
python3 "$HOME/quern/cloud/runpod/remote/analyze_gpt_oss_breakdown.py" "$HOME/quern-gpt-oss-nsys-run.log" | tee -a "$RESULT_FILE"

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
exit 0
