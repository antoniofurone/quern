#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_moe_qualify_battery_qualification.sh over SSH). Issue #86:
# the one piece of #65's real-weights qualification deliberately left
# open in docs/benchmarks/qwen3-moe-qualification.md -- the full
# `qualify.py` quality battery (6 prompts, varied JSON extraction/PII/
# logic/tool-call tasks) against real `Qwen3-30B-A3B` weights, not just
# the single short "capital of France" generation that file already
# covers. Deferred twice already because CPU-only decode measured at
# ~0.1-0.3 tok/s (same file) made 6 prompts totalling ~970 max_tokens
# impractical in one sitting. What changed since: #99/#101/#111/#116's
# batched native-BF16 GPU GEMM work for the MoE expert path, measured
# at ~8-10 decode tok/s on real hardware (see
# docs/benchmarks/moe-batched-native-bf16-gemm.md,
# moe-int8-vram-residency-qwen3-30b.md) -- roughly a season's worth of
# issues, not a guess, and the reason this is practical to run now.
#
# --no-think, same convention as every other qualify.py invocation in
# this directory (gpu_forward_pass_check.sh et al.) -- Qwen3's
# reasoning mode would multiply token counts well past "one sitting"
# for no extra signal this check needs.
#
# qualify.py itself gained a --max-ram-pct passthrough as part of this
# issue -- every other real-weights script against this checkpoint
# needed it (see MAX_RAM_PCT below) to avoid the exact OOM kill
# qwen3-moe-qualification.md's runs 2/3 hit, but qualify.py had no way
# to forward it to the `quern serve` it starts until now.
set -euo pipefail

BRANCH="${1:?usage: qwen3_moe_qualify_battery_check.sh <branch-or-commit> [hf-repo]}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
RESULT_FILE="$HOME/quern-moe-qualify-battery-result.txt"
REPORT_FILE="$HOME/quern-moe-qualify-battery-report.json"
# Same reasoning as the other Qwen3-30B-A3B remote scripts' own
# MAX_RAM_PCT=20: the default host-RAM budget has reproducibly
# OOM-killed while loading this ~57GB checkpoint under RunPod's
# tighter-than-nominal cgroup limits (see qwen3-moe-qualification.md's
# runs 2/3).
MAX_RAM_PCT=20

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
DL_START=$(date +%s)
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
DL_ELAPSED=$(( $(date +%s) - DL_START ))
set -e
echo "download took ${DL_ELAPSED}s" | tee -a "$RESULT_FILE"
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== free -h (after download, before load) ==" | tee -a "$RESULT_FILE"
free -h | tee -a "$RESULT_FILE"

echo "== qualify.py: --gpu, --no-think, real Qwen3-30B-A3B weights (6 prompts + tool-call round trip) ==" | tee -a "$RESULT_FILE"
set +e
QUALIFY_START=$(date +%s)
python3 "$HOME/quern/scripts/qualify.py" \
  --binary "$HOME/quern/target/release/quern" \
  --model-dir "$MODEL_DIR" \
  --gpu --no-think \
  --threads "$(nproc)" \
  --max-ram-pct "$MAX_RAM_PCT" \
  --port 8099 \
  --timeout 300 \
  --startup-timeout 300 \
  --out "$REPORT_FILE" 2>&1 | tee -a "$RESULT_FILE"
QUALIFY_EXIT=${PIPESTATUS[0]}
QUALIFY_ELAPSED=$(( $(date +%s) - QUALIFY_START ))
set -e
echo "qualify.py took ${QUALIFY_ELAPSED}s, exit=$QUALIFY_EXIT" | tee -a "$RESULT_FILE"

if [[ "$QUALIFY_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$QUALIFY_EXIT (qualify.py failed) ==" | tee -a "$RESULT_FILE"
  exit "$QUALIFY_EXIT"
fi

echo "== Full report ($REPORT_FILE) ==" | tee -a "$RESULT_FILE"
cat "$REPORT_FILE" | tee -a "$RESULT_FILE"

echo "== RESULT_MARKER exit=0 (qualify.py battery completed) ==" | tee -a "$RESULT_FILE"
exit 0
