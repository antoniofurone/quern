#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_moe_gpu_vram_qualification.sh over SSH). Answers the one
# part of issue #84's own qualification that qwen3_moe_gpu_check.sh's
# --max 16 run doesn't: does GpuMatmul's unconditional, unbounded
# weight cache (src/gpu.rs's own module doc comment flags this as a
# real, untested OOM risk for a model whose MoE experts don't all fit
# in VRAM) actually threaten the RTX 4090's 24GB against
# Qwen3-30B-A3B's ~113GB of f32-decoded MoE expert weights alone (128
# experts * 3 matrices * 48 layers, ~18.9MB each at f32) -- and, if it
# does, whether matmul_wt_cached's existing Err-on-alloc-failure ->
# CPU-fallback path (the same "degrade, don't crash" pattern as every
# other GPU error in this codebase) actually saves the run, or whether
# something less graceful happens instead. A longer generation than
# qwen3_moe_gpu_check.sh's --max 16 on purpose: with 8-of-128 experts
# selected per layer per token, a short run may statistically touch
# too small a fraction of experts to say anything about this.
set -euo pipefail

BRANCH="${1:?usage: qwen3_moe_gpu_vram_check.sh <git-branch-or-commit>}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
RESULT_FILE="$HOME/quern-qwen3-moe-gpu-vram-result.txt"
MEM_LOG="$HOME/quern-qwen3-moe-gpu-vram-memlog.csv"
PROMPT="The capital of France is"
MAX_TOKENS=200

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
python3 scripts/fetch_hf_model.py --repo "$MODEL_REPO" --out "models/$MODEL_DIR_NAME" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== free -h (after download, before load -- this run's own cgroup/host RAM, for comparison against qwen3-moe-qualification.md's own run history) ==" | tee -a "$RESULT_FILE"
free -h | tee -a "$RESULT_FILE"

echo "== Starting background GPU memory sampler (every 3s, nvidia-smi --query-gpu, csv) ==" | tee -a "$RESULT_FILE"
# Both stdout *and* stderr redirected away from this script's own fds --
# found the hard way (2026-12-26, first run of this script): leaving
# stderr attached (only stdout was redirected to $MEM_LOG) kept the SSH
# session that invoked this whole script from ever closing, even well
# after this script itself had finished and written its own
# RESULT_MARKER line, because the backgrounded subshell's inherited
# stderr fd was still open on that channel. `disown` on top so the
# shell's own job table doesn't hold a reference either.
(
  echo "timestamp,memory.used_mib,memory.total_mib,utilization.gpu_pct"
  while true; do
    echo "$(date -u +%FT%T.%3NZ),$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"
    sleep 3
  done
) > "$MEM_LOG" 2>&1 &
SAMPLER_PID=$!
disown "$SAMPLER_PID" 2>/dev/null || true
trap 'kill "$SAMPLER_PID" 2>/dev/null || true' EXIT

echo "== CLI run: --gpu, --max $MAX_TOKENS (long enough to statistically touch many of the 128 experts/layer) ==" | tee -a "$RESULT_FILE"
set +e
timeout 1800 env QUERN_LOG_FORMAT=json ./target/release/quern --model-dir "models/$MODEL_DIR_NAME" \
  --seed 42 --temp 0 --max "$MAX_TOKENS" --gpu "$PROMPT" >/tmp/moe_gpu_long.out 2>/tmp/moe_gpu_long.log
RUN_EXIT=$?
set -e
echo "exit=$RUN_EXIT" | tee -a "$RESULT_FILE"
cat /tmp/moe_gpu_long.out | tee -a "$RESULT_FILE"
grep -E '"model weights loaded"|"generation complete"' /tmp/moe_gpu_long.log | tee -a "$RESULT_FILE" || echo "(no load/generation-complete line found)" | tee -a "$RESULT_FILE"

echo "== Checking the run actually activated the GPU (not a silent CPU fallback from the start) ==" | tee -a "$RESULT_FILE"
if grep -qi "GPU active for matmul" /tmp/moe_gpu_long.log; then
  echo "CONFIRMED: run logged 'GPU active for matmul (cuBLAS)'" | tee -a "$RESULT_FILE"
  GPU_ACTIVATED=0
else
  echo "WARNING: 'GPU active for matmul' not found -- it may have silently fallen back to CPU from the start" | tee -a "$RESULT_FILE"
  GPU_ACTIVATED=1
fi

echo "== Checking for any per-call GPU->CPU fallback during the run (the graceful-degradation path under OOM, per gpu.rs's own doc comment) ==" | tee -a "$RESULT_FILE"
FALLBACK_COUNT=$(grep -ci "GPU matmul failed for this call; falling back to the CPU" /tmp/moe_gpu_long.log || true)
echo "fallback_count=$FALLBACK_COUNT" | tee -a "$RESULT_FILE"
if [[ "$FALLBACK_COUNT" -gt 0 ]]; then
  echo "At least one call fell back to CPU mid-run -- almost certainly a device alloc failure (VRAM exhausted by the cache), not a transient error. Grep /tmp/moe_gpu_long.log for the exact cuBLAS/driver error if investigating further." | tee -a "$RESULT_FILE"
fi

kill "$SAMPLER_PID" 2>/dev/null || true
trap - EXIT
echo "== GPU memory over time (see $MEM_LOG for the full series) ==" | tee -a "$RESULT_FILE"
cat "$MEM_LOG" | tee -a "$RESULT_FILE"

OVERALL_EXIT=0
if [[ "$RUN_EXIT" -ne 0 || "$GPU_ACTIVATED" -ne 0 ]]; then
  OVERALL_EXIT=1
fi
echo "== RESULT_MARKER exit=$OVERALL_EXIT (run=$RUN_EXIT gpu_activated=$GPU_ACTIVATED fallback_count=$FALLBACK_COUNT) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
