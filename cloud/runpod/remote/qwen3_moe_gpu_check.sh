#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_moe_gpu_qualification.sh over SSH, not meant to be run by
# hand unless debugging that script). Answers the question
# docs/benchmarks/qwen3-moe-qualification.md's "Still open" section
# left for last: now that issue #65's real-weights qualification
# (remote/qwen3_moe_check.sh) confirmed the MoE forward pass works on
# real `Qwen3-30B-A3B` weights, CPU-only -- and now that reading
# src/qwen3.rs/src/gpu.rs directly (not assumed) confirmed issue #77's
# `gpu::Matmul` dispatcher already covers the MoE path too, since
# `swiglu` is shared by both the dense MLP and every selected expert --
# does `--gpu` actually help (or hurt) on this model, the way issue
# #77's own qualification measured for the much smaller dense
# `Qwen3-0.6B`? Same shape as remote/gpu_forward_pass_check.sh, minus
# the qualify.py quality battery (impractical at this model's ~0.2-0.3
# tok/s CPU decode speed, already documented) and minus the cuBLAS-
# runtime-install step, which cloud-init on this image already has by
# the time it reaches a CPU-only MoE pod successfully (confirmed on
# every prior qwen3_moe_check.sh run) -- kept here anyway as a safety
# net in case a future pod's image doesn't.
set -euo pipefail

BRANCH="${1:?usage: qwen3_moe_gpu_check.sh <git-branch-or-commit>}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
RESULT_FILE="$HOME/quern-qwen3-moe-gpu-result.txt"
PROMPT="The capital of France is"

{
  echo "== $(date -u +%FT%TZ) =="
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
cd "$HOME/quern"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== cargo build --release --features gpu ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tail -20 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi

echo "== Downloading $MODEL_REPO (sharded, ~61GB -- see model.safetensors.index.json's own total_size) ==" | tee -a "$RESULT_FILE"
set +e
DL_START=$(date +%s)
python3 scripts/fetch_hf_model.py --repo "$MODEL_REPO" --out "models/$MODEL_DIR_NAME" 2>&1 | tee -a "$RESULT_FILE"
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

run_cli() {
  # $1: label, $2: extra quern flags ("" or "--gpu"), $3: stdout file,
  # $4: stderr/log file. Same --seed/--temp/--max as
  # qwen3_moe_check.sh's own CPU-only run, for a fair before/after
  # comparison against that file's already-recorded results.
  echo "== CLI run: $1 ==" | tee -a "$RESULT_FILE"
  set +e
  # shellcheck disable=SC2086
  timeout 900 env QUERN_LOG_FORMAT=json ./target/release/quern --model-dir "models/$MODEL_DIR_NAME" \
    --seed 42 --temp 0 --max 16 $2 "$PROMPT" >"$3" 2>"$4"
  local exit_code=$?
  set -e
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  cat "$3" | tee -a "$RESULT_FILE"
  grep -E '"model weights loaded"|"generation complete"' "$4" | tee -a "$RESULT_FILE" || echo "(no load/generation-complete line found)" | tee -a "$RESULT_FILE"
  return "$exit_code"
}

CPU_EXIT=0
run_cli "CPU (no --gpu)" "" /tmp/moe_cpu.out /tmp/moe_cpu.log || CPU_EXIT=$?
GPU_EXIT=0
run_cli "--gpu" "--gpu" /tmp/moe_gpu.out /tmp/moe_gpu.log || GPU_EXIT=$?

echo "== Checking the --gpu run actually activated the GPU (not a silent CPU fallback) ==" | tee -a "$RESULT_FILE"
if grep -qi "GPU active for matmul" /tmp/moe_gpu.log; then
  echo "CONFIRMED: --gpu run logged 'GPU active for matmul (cuBLAS)'" | tee -a "$RESULT_FILE"
  GPU_ACTIVATED=0
else
  echo "WARNING: 'GPU active for matmul' not found in --gpu run's logs -- it may have silently fallen back to CPU, see gpu::Matmul::new's own warn! calls for why" | tee -a "$RESULT_FILE"
  GPU_ACTIVATED=1
fi

echo "== Token-for-token diff (CPU vs --gpu) ==" | tee -a "$RESULT_FILE"
echo "Not necessarily an exact match: cuBLAS and the CPU/rayon path accumulate" | tee -a "$RESULT_FILE"
echo "floating-point sums in a different order, so a late greedy-decode token" | tee -a "$RESULT_FILE"
echo "*can* legitimately flip to a different (similarly-likely) argmax without" | tee -a "$RESULT_FILE"
echo "indicating a bug -- same caveat as issue #77's own dense-model check." | tee -a "$RESULT_FILE"
if diff -u /tmp/moe_cpu.out /tmp/moe_gpu.out | tee -a "$RESULT_FILE"; then
  echo "MATCH: --gpu produced byte-identical output to CPU" | tee -a "$RESULT_FILE"
else
  echo "DIVERGED: see diff above -- read it alongside the caveat just printed" | tee -a "$RESULT_FILE"
fi

OVERALL_EXIT=0
if [[ "$CPU_EXIT" -ne 0 || "$GPU_EXIT" -ne 0 || "$GPU_ACTIVATED" -ne 0 ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (cpu=$CPU_EXIT gpu=$GPU_EXIT gpu_activated=$GPU_ACTIVATED) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
