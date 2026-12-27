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
python3 "$HOME/quern/cloud/runpod/remote/analyze_breakdown.py" "$LOG_FILE" | tee -a "$RESULT_FILE"

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
exit 0
