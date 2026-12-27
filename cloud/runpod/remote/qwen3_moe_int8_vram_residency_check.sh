#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_moe_int8_vram_residency_qualification.sh over SSH). The
# "fondamentale" test the user asked for when closing #118: does
# int8's smaller GPU-cache footprint (~30GB for Qwen3-30B-A3B's MoE
# experts, vs ~60GB at BF16, per performance-summary.md's own MoE
# section) actually let more experts stay resident under VRAM
# pressure, cutting cache misses, relative to BF16 -- #118's own
# original motivating promise, never yet measured at MoE scale (its
# own real-hardware work ended up finding two unrelated dense-model
# bugs instead, see gpu-int8-widen-qwen3-diagnostic.md).
#
# Reuses qwen3_moe_profile_single_token_decode.sh's own instrumentation
# (RUST_LOG=debug "forward_batch breakdown", parsed by the shared
# analyze_breakdown.py) but runs it TWICE on the same pod, same model,
# same --max-vram-pct -- once plain --gpu (BF16 cache), once --gpu
# --quantize (int8 cache) -- so the per-category "experts" gpu_miss
# counts from analyze_breakdown.py's own summary are the real
# before/after this question needs. A fixed, deliberately-constrained
# --max-vram-pct (not the default) is the whole point: at 80GB free on
# an A100, BF16's ~60GB and int8's ~30GB would both fit comfortably
# with little eviction, telling us nothing -- VRAM_PCT below is picked
# to sit between the two footprints.
set -euo pipefail

BRANCH="${1:?usage: qwen3_moe_int8_vram_residency_check.sh <branch-or-commit> [hf-repo] [max-tokens] [vram-pct]}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
RESULT_FILE="$HOME/quern-moe-int8-vram-result.txt"
BF16_LOG="$HOME/quern-moe-int8-vram-bf16.log"
QUANT_LOG="$HOME/quern-moe-int8-vram-quant.log"
# Long enough to touch many of the 128 experts/layer repeatedly (so a
# miss-rate difference between runs is actually visible), short enough
# to keep the cloud bill sane on an A100.
MAX_TOKENS="${3:-60}"
# Between int8's ~30GB and BF16's ~60GB footprint for this model's MoE
# experts (see this file's own header comment) -- forces BF16 to evict
# while int8 should mostly fit, on an 80GB A100 (~78-79GB free before
# quern starts).
VRAM_PCT="${4:-50}"
# Same reasoning as qwen3_moe_profile_single_token_decode.sh's own
# MAX_RAM_PCT=20: the default host-RAM budget has reproducibly OOM-killed
# while loading this ~57GB checkpoint under RunPod's tighter-than-nominal
# cgroup limits.
MAX_RAM_PCT=20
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

echo "== Downloading $MODEL_REPO (sharded, ~61GB) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

run_one() {
  local label="$1" log_file="$2"; shift 2
  echo "== Generation: $label ($MAX_TOKENS tokens, --max-vram-pct $VRAM_PCT, RUST_LOG=debug) ==" | tee -a "$RESULT_FILE"
  set +e
  QUERN_LOG_FORMAT=json RUST_LOG=debug "$HOME/quern/target/release/quern" --model-dir "$MODEL_DIR" \
    --seed 42 --temp 0 --max "$MAX_TOKENS" --max-ram-pct "$MAX_RAM_PCT" --gpu --max-vram-pct "$VRAM_PCT" "$@" "$PROMPT" \
    </dev/null >"$log_file" 2>&1
  local run_exit=$?
  set -e
  if [[ "$run_exit" -ne 0 ]]; then
    echo "== RESULT_MARKER($label) exit=$run_exit (generation failed -- see $log_file) ==" | tee -a "$RESULT_FILE"
    tail -40 "$log_file" | tee -a "$RESULT_FILE"
    return "$run_exit"
  fi
  echo "== Generated text ($label) ==" | tee -a "$RESULT_FILE"
  grep -v '"message":"forward' "$log_file" | tail -5 | tee -a "$RESULT_FILE"
  echo "" | tee -a "$RESULT_FILE"
  echo "== Per-decode-step breakdown ($label) ==" | tee -a "$RESULT_FILE"
  python3 "$HOME/quern/cloud/runpod/remote/analyze_breakdown.py" "$log_file" | tee -a "$RESULT_FILE"
  return 0
}

run_one "BF16" "$BF16_LOG"
BF16_EXIT=$?
run_one "INT8 (--quantize)" "$QUANT_LOG" --quantize
QUANT_EXIT=$?

OVERALL_EXIT=0
if [[ "$BF16_EXIT" -ne 0 || "$QUANT_EXIT" -ne 0 ]]; then
  OVERALL_EXIT=1
fi
echo "== RESULT_MARKER exit=$OVERALL_EXIT (bf16=$BF16_EXIT quantize=$QUANT_EXIT) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
