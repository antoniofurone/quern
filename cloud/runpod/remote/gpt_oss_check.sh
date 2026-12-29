#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_qualification.sh over SSH, not meant to be run by hand
# unless debugging that script). Answers issue #134's "Still open"
# question (see docs/models/gpt-oss.md): does the gpt-oss forward pass
# (windowed + sinks attention, YaRN RoPE, fused-tensor MoE dispatch)
# actually load and run against real weight data -- not just resolve the
# right tensor *names* (already confirmed without downloading anything),
# but produce a real, sane completion -- on CPU, on `--gpu`, and does
# `scripts/qualify.py`'s quality battery pass on each? Same cuBLAS/Rust
# setup and CPU-vs-GPU-diff/qualify.py shape as
# remote/gpu_forward_pass_check.sh (issue #77's own), plus
# remote/qwen3_moe_check.sh's OOM-retry safety net: this model is a
# comparable ~38GB of BF16 weights to that script's ~57GB real target,
# and that exact class of pod (a RunPod cgroup memory limit well below
# the host's own advertised RAM) already caused a real SIGKILL there --
# applied here pre-emptively rather than re-discovering it the expensive
# way.
set -euo pipefail

BRANCH="${1:?usage: gpt_oss_check.sh <git-branch-or-commit>}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
RESULT_FILE="$HOME/quern-gpt-oss-result.txt"
PROMPT="The capital of France is"

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== Testing: $MODEL_REPO @ branch $BRANCH =="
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
  # Some RunPod base images (seen on an H100 pod, not the RTX 4090 ones
  # this script was first written against) already ship a conflicting
  # NVIDIA CUDA apt source list with a different `Signed-By` keyring
  # path, which makes `apt-get update` fail outright ("Conflicting
  # values set for option Signed-By") once this fresh keyring package
  # adds its own -- remove any pre-existing one first, NVIDIA's own
  # documented fix for this exact error.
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
cd "$HOME/quern"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== cargo build --release --features gpu (one binary serves both the CPU and --gpu runs below) ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tail -20 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi

echo "== Downloading $MODEL_REPO (sharded, ~38GB -- see model.safetensors.index.json's own total_size) ==" | tee -a "$RESULT_FILE"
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

echo "== du -sh (actual on-disk size after download) ==" | tee -a "$RESULT_FILE"
du -sh "models/$MODEL_DIR_NAME" | tee -a "$RESULT_FILE"
echo "== free -h (after download, before load) ==" | tee -a "$RESULT_FILE"
free -h | tee -a "$RESULT_FILE"

run_cli() {
  # $1: label, $2: extra quern flags ("" or "--gpu", word-split on
  # purpose, never user-controlled), $3: stdout file, $4: stderr/log
  # file, $5: timeout in seconds. Same --seed/--temp/--max shape as
  # remote/qwen3_moe_check.sh/remote/gpu_forward_pass_check.sh, for a
  # directly comparable CPU-vs-GPU pair.
  local label="$1" extra_flags="$2" out_file="$3" log_file="$4" timeout_s="$5"
  echo "== CLI run: $label ==" | tee -a "$RESULT_FILE"
  set +e
  # shellcheck disable=SC2086 # extra_flags is intentionally word-split (0 or 1 flags, never user-controlled)
  timeout "$timeout_s" env QUERN_LOG_FORMAT=json ./target/release/quern --model-dir "models/$MODEL_DIR_NAME" \
    --seed 42 --temp 0 --max 16 $extra_flags "$PROMPT" >"$out_file" 2>"$log_file"
  local exit_code=$?
  # Same reasoning as remote/qwen3_moe_check.sh's own run_generation:
  # `set -e` must stay off through this function's `return`, or a
  # non-zero exit here aborts the whole script before the caller's own
  # OOM-retry logic ever runs.
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  cat "$out_file" | tee -a "$RESULT_FILE"
  grep -E '"model weights loaded"|"generation complete"' "$log_file" | tee -a "$RESULT_FILE" || echo "(no load/generation-complete line found)" | tee -a "$RESULT_FILE"
  if [[ "$exit_code" -ne 0 ]]; then
    echo "-- full stderr (generation failed) --" | tee -a "$RESULT_FILE"
    tail -100 "$log_file" | tee -a "$RESULT_FILE"
  fi
  return "$exit_code"
}

# Retries once with --quantize (smaller RAM footprint, int8 instead of
# decoded f32 -- see ModelWeights::quantize's own doc comment) if the
# unquantized attempt was OOM-killed (137) or hit this function's own
# timeout (124) -- see this script's own top comment for why that's a
# real, previously-observed risk at this model's weight size, not
# speculative. $1/$2/$3/$4/$5 same as run_cli's own; $6: extra label
# suffix for the retry's own log/out files.
run_cli_with_oom_retry() {
  local label="$1" extra_flags="$2" out_file="$3" log_file="$4" timeout_s="$5"
  local exit_code=0
  run_cli "$label" "$extra_flags" "$out_file" "$log_file" "$timeout_s" || exit_code=$?
  if [[ "$exit_code" -eq 137 || "$exit_code" -eq 124 ]]; then
    echo "== $label failed with exit=$exit_code (137=OOM-killed, 124=timeout) -- retrying with --quantize ==" | tee -a "$RESULT_FILE"
    local retry_flags="$extra_flags --quantize"
    exit_code=0
    run_cli "$label (quantized retry)" "$retry_flags" "$out_file" "$log_file" "$timeout_s" || exit_code=$?
  fi
  return "$exit_code"
}

CPU_EXIT=0
run_cli_with_oom_retry "CPU (no --gpu)" "" /tmp/gpt_oss_cpu.out /tmp/gpt_oss_cpu.log 900 || CPU_EXIT=$?
GPU_EXIT=0
run_cli_with_oom_retry "--gpu" "--gpu" /tmp/gpt_oss_gpu.out /tmp/gpt_oss_gpu.log 900 || GPU_EXIT=$?

echo "== Checking the --gpu run actually activated the GPU (not a silent CPU fallback) ==" | tee -a "$RESULT_FILE"
if grep -qi "GPU active for matmul" /tmp/gpt_oss_gpu.log; then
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
echo "indicating a bug -- same caveat as issue #77's/#65's own checks." | tee -a "$RESULT_FILE"
if diff -u /tmp/gpt_oss_cpu.out /tmp/gpt_oss_gpu.out | tee -a "$RESULT_FILE"; then
  echo "MATCH: --gpu produced byte-identical output to CPU" | tee -a "$RESULT_FILE"
else
  echo "DIVERGED: see diff above -- read it alongside the caveat just printed" | tee -a "$RESULT_FILE"
fi

run_qualify() {
  # $1: label, $2: extra qualify.py flags ("" or "--gpu"), $3: output
  # JSON path. No --no-think here (unlike the Qwen3 scripts' own calls):
  # qualify.py's own --no-think flag is documented as "Qwen3-style
  # reasoning models only" -- gpt-oss controls reasoning effort through
  # its chat template instead (a "Reasoning: low/medium/high" system
  # line), which qualify.py doesn't drive today.
  echo "== qualify.py: $1 ==" | tee -a "$RESULT_FILE"
  set +e
  python3 scripts/qualify.py --model-dir "models/$MODEL_DIR_NAME" --port 8099 $2 --out "$3" 2>&1 | tee -a "$RESULT_FILE"
  local exit_code=${PIPESTATUS[0]}
  set -e
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  return "$exit_code"
}

QUALIFY_CPU_EXIT=0
run_qualify "CPU config" "" "$HOME/quern-qualify-cpu.json" || QUALIFY_CPU_EXIT=$?
QUALIFY_GPU_EXIT=0
run_qualify "--gpu config" "--gpu" "$HOME/quern-qualify-gpu.json" || QUALIFY_GPU_EXIT=$?

# Overall pass/fail: both CLI runs exited 0 (possibly after the
# --quantize retry), --gpu actually activated the GPU, and both
# qualify.py runs completed -- *not* the CPU/GPU output diff, which is
# informational only (see the caveat printed above), same posture as
# remote/gpu_forward_pass_check.sh's own.
OVERALL_EXIT=0
if [[ "$CPU_EXIT" -ne 0 || "$GPU_EXIT" -ne 0 || "$GPU_ACTIVATED" -ne 0 || "$QUALIFY_CPU_EXIT" -ne 0 || "$QUALIFY_GPU_EXIT" -ne 0 ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (cpu=$CPU_EXIT gpu=$GPU_EXIT gpu_activated=$GPU_ACTIVATED qualify_cpu=$QUALIFY_CPU_EXIT qualify_gpu=$QUALIFY_GPU_EXIT) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
