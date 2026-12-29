#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_profile_single_token_decode_qualification.sh over SSH).
# Issue #134's performance follow-up: instrument the single-request
# GPU/CPU decode path instead of guessing a fifth time at where the
# remaining ~150-200x gap from llama.cpp's real RTX 4090 number goes
# (see docs/models/gpt-oss.md's "Performance" section for the four
# fixes already applied and the numbers each one produced). Same
# methodology as issue #103's qwen3_moe_profile_single_token_decode.sh.
#
# A single unbatched `quern` generation (CPU or `--gpu`, selected by
# the 4th argument) against the real gpt-oss-20b checkpoint, with
# RUST_LOG=debug, parsing the `forward_batch breakdown` log line
# gpt_oss.rs's forward_batch now emits (embed/attn/mlp_norm/router/
# experts/lm_head cache-miss and timing breakdown -- one category
# fewer than qwen3.rs's own: no dense-FFN branch, since every gpt-oss
# layer is MoE, and mlp_norm/router/experts are split out instead of
# one combined moe_ms, since gpt-oss's fused-tensor MoE dispatch has
# its own router/expert cost split worth seeing separately).
set -euo pipefail

BRANCH="${1:?usage: gpt_oss_profile_single_token_decode.sh <branch-or-commit> [hf-repo] [max-tokens] [cpu|gpu]}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
# 20 by default, same as qwen3's own profiling script -- enough steady-
# state decode steps (after the 3-step cold-cache warm-up the analyzer
# skips) to average over, without an excessively long/costly cloud run.
MAX_TOKENS="${3:-20}"
# "cpu" or "gpu" -- which path to instrument. Not both in one run: the
# two runs would need separate log files anyway, and gpt-oss's CPU and
# GPU decode paths take different code (`expert_mlp`'s is_gpu_active
# branch), so there is no single run that profiles both at once.
MODE="${4:-gpu}"
RESULT_FILE="$HOME/quern-gpt-oss-profile-result.txt"
LOG_FILE="$HOME/quern-gpt-oss-profile-run.log"
PROMPT="Tell me a short fact about the planet Mars."

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== Profiling: $MODEL_REPO @ branch $BRANCH, mode=$MODE =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
  echo "== free -h =="
  free -h
  echo "== df -h (disk) =="
  df -h /
} | tee "$RESULT_FILE"

echo "== Checking for cuBLAS runtime (matches quern's pinned cuda-12000 feature) ==" | tee -a "$RESULT_FILE"
if ldconfig -p | grep -q libcublas.so; then
  echo "libcublas.so already present -- skipping install" | tee -a "$RESULT_FILE"
else
  distro_codename="$(. /etc/os-release && echo "${VERSION_ID}" | tr -d '.')"
  KEYRING_DEB="cuda-keyring_1.1-1_all.deb"
  curl -fsSL -o "/tmp/$KEYRING_DEB" \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${distro_codename}/x86_64/$KEYRING_DEB"
  # See gpt_oss_check.sh's own comment: some RunPod base images (seen
  # on an H100 pod) already ship a conflicting NVIDIA CUDA apt source
  # list, which makes `apt-get update` fail outright once this fresh
  # keyring package adds its own -- remove any pre-existing one first.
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

echo "== cargo build --release --features gpu (one binary serves both the CPU and --gpu modes) ==" | tee -a "$RESULT_FILE"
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

GPU_FLAG=""
if [[ "$MODE" == "gpu" ]]; then
  GPU_FLAG="--gpu"
fi

echo "== Generation ($MAX_TOKENS tokens, mode=$MODE, RUST_LOG=debug) ==" | tee -a "$RESULT_FILE"
set +e
QUERN_LOG_FORMAT=json RUST_LOG=debug "$HOME/quern/target/release/quern" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" $GPU_FLAG "$PROMPT" \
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
python3 "$HOME/quern/cloud/runpod/remote/analyze_gpt_oss_breakdown.py" "$LOG_FILE" | tee -a "$RESULT_FILE"

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
exit 0
