#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_dense_int8_profile_qualification.sh over SSH). Issue #118's
# own follow-up: the cache-sharing fix plus removing the widening
# kernel's per-element division (gpu.rs's int8_bits_to_f32) neither one
# closed the --quantize-vs-BF16 gap on real Qwen2.5-0.5B/Llama-3.1-8B
# hardware runs (still ~3.3-3.6x slower on decode after both fixes).
# Qwen3 is the only architecture that already logs
# Matmul::gpu_cache_stats()/gpu_timing_stats() per forward_batch call
# (see qwen3.rs's own "forward_batch breakdown" debug line) -- so
# instead of adding that instrumentation to qwen2.rs/llama.rs first,
# this reuses it on a small dense Qwen3 checkpoint to see directly
# whether --quantize is missing the GPU cache on (near) every call, or
# hitting it and still paying some other per-call cost.
#
# Two full generations, same prompt/seed, RUST_LOG=debug: one BF16
# (default), one --quantize, each parsed with the same per-step
# breakdown this project already uses for the Qwen3-30B-A3B MoE
# profiling (qwen3_moe_profile_single_token_decode.sh) -- factored out
# into analyze_breakdown.py (this directory) so both scripts run the
# same parser instead of drifting apart.
set -euo pipefail

BRANCH="${1:?usage: gpu_int8_profile_qwen3_dense.sh <branch-or-commit> [hf-repo] [max-tokens]}"
MODEL_REPO="${2:-Qwen/Qwen3-0.6B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
RESULT_FILE="$HOME/quern-int8-profile-result.txt"
BF16_LOG="$HOME/quern-int8-profile-bf16.log"
QUANT_LOG="$HOME/quern-int8-profile-quant.log"
MAX_TOKENS="${3:-20}"
PROMPT="Tell me a short fact about the planet Mars."

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
  echo "== nproc (vCPU count) =="
  nproc
  echo "== free -h (system RAM) =="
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

echo "== Downloading $MODEL_REPO ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

run_generation() {
  # $1: label, $2: extra CLI flags (e.g. "--quantize"), $3: log file
  echo "== Generation: $1 ($MAX_TOKENS tokens, RUST_LOG=debug) ==" | tee -a "$RESULT_FILE"
  set +e
  # shellcheck disable=SC2086
  QUERN_LOG_FORMAT=json RUST_LOG=debug "$HOME/quern/target/release/quern" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --gpu $2 "$PROMPT" \
    </dev/null >"$3" 2>&1
  local run_exit=$?
  set -e
  if [[ "$run_exit" -ne 0 ]]; then
    echo "== RESULT_MARKER exit=$run_exit ($1 generation failed -- see $3) ==" | tee -a "$RESULT_FILE"
    tail -40 "$3" | tee -a "$RESULT_FILE"
    exit "$run_exit"
  fi
  echo "== $1: generated text ==" | tee -a "$RESULT_FILE"
  grep -v '"message":"forward' "$3" | tail -5 | tee -a "$RESULT_FILE"
}

run_generation "BF16 (default)" "" "$BF16_LOG"
run_generation "--quantize" "--quantize" "$QUANT_LOG"

for pair in "BF16:$BF16_LOG" "quantize:$QUANT_LOG"; do
  label="${pair%%:*}"
  log="${pair##*:}"
  echo "== Per-decode-step breakdown: $label ==" | tee -a "$RESULT_FILE"
  python3 "$HOME/quern/cloud/runpod/remote/analyze_breakdown.py" "$log" | tee -a "$RESULT_FILE"
done

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
