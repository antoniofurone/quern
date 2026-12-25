#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_forward_pass_qualification.sh over SSH, not meant to be run by hand
# unless debugging that script). Answers the open question in
# docs/benchmarks/gpu-wired-forward-pass.md (issue #77): once
# gpu::Matmul is actually wired into a real forward pass (qwen3.rs), does
# --gpu produce the same tokens as the CPU path, and is the per-call
# host<->device transfer cost worth paying? remote/gpu_matmul_check.sh
# (issue #61) only ever checked the cuBLAS kernel in isolation on one
# small random matmul -- this is the first time a whole real model's
# forward pass runs on an actual GPU.
#
# Same cuBLAS-runtime-presence / Rust-toolchain setup as
# gpu_matmul_check.sh (see that file's own comments for why each step is
# there); the new part starts at "Downloading Qwen3-0.6B" below.
set -euo pipefail

BRANCH="${1:?usage: gpu_forward_pass_check.sh <git-branch-or-commit>}"
RESULT_FILE="$HOME/quern-gpu-forward-pass-result.txt"
PROMPT="Explain in one sentence why the sky is blue."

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

echo "== Cloning quern @ $BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern"
cd "$HOME/quern"
git rev-parse HEAD | tee -a "$RESULT_FILE"

command -v python3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3; }

echo "== Downloading Qwen3-0.6B (ungated, no token needed) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo Qwen/Qwen3-0.6B --out models/Qwen3-0.6B 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== cargo build --release --features gpu ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi

run_cli() {
  # $1: label, $2: extra quern flags (e.g. "--gpu" or ""), $3: stdout
  # file, $4: stderr/log file. QUERN_LOG_FORMAT=json so the
  # "generation complete" line (prefill/decode tokens-per-sec) can be
  # parsed back out, same convention as scripts/bench.py.
  echo "== CLI run: $1 ==" | tee -a "$RESULT_FILE"
  set +e
  # shellcheck disable=SC2086
  QUERN_LOG_FORMAT=json ./target/release/quern --model-dir models/Qwen3-0.6B \
    --seed 42 --temp 0 --max 64 $2 "$PROMPT" >"$3" 2>"$4"
  local exit_code=$?
  set -e
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  cat "$3" | tee -a "$RESULT_FILE"
  grep '"generation complete"' "$4" | tail -1 | tee -a "$RESULT_FILE" || echo "(no 'generation complete' line found)" | tee -a "$RESULT_FILE"
  return "$exit_code"
}

CPU_EXIT=0
run_cli "CPU (no --gpu)" "" /tmp/cpu.out /tmp/cpu.log || CPU_EXIT=$?
GPU_EXIT=0
run_cli "--gpu" "--gpu" /tmp/gpu.out /tmp/gpu.log || GPU_EXIT=$?

echo "== Checking the --gpu run actually activated the GPU (not a silent CPU fallback) ==" | tee -a "$RESULT_FILE"
if grep -qi "GPU active for matmul" /tmp/gpu.log; then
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
echo "indicating a bug -- see gpu.rs's own tolerance-based unit test for the" | tee -a "$RESULT_FILE"
echo "single-matmul version of the same caveat. Recorded here as information," | tee -a "$RESULT_FILE"
echo "not as this script's pass/fail criterion." | tee -a "$RESULT_FILE"
if diff -u /tmp/cpu.out /tmp/gpu.out | tee -a "$RESULT_FILE"; then
  echo "MATCH: --gpu produced byte-identical output to CPU" | tee -a "$RESULT_FILE"
else
  echo "DIVERGED: see diff above -- read it alongside the caveat just printed" | tee -a "$RESULT_FILE"
fi

run_qualify() {
  # $1: label, $2: extra qualify.py flags, $3: output JSON path
  echo "== qualify.py: $1 ==" | tee -a "$RESULT_FILE"
  set +e
  python3 scripts/qualify.py --model-dir models/Qwen3-0.6B --no-think --port 8099 $2 --out "$3" 2>&1 | tee -a "$RESULT_FILE"
  local exit_code=${PIPESTATUS[0]}
  set -e
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  return "$exit_code"
}

QUALIFY_CPU_EXIT=0
run_qualify "CPU config" "" "$HOME/quern-qualify-cpu.json" || QUALIFY_CPU_EXIT=$?
QUALIFY_GPU_EXIT=0
run_qualify "--gpu config" "--gpu" "$HOME/quern-qualify-gpu.json" || QUALIFY_GPU_EXIT=$?

# Overall pass/fail: both CLI runs exited 0, --gpu actually activated the
# GPU (a silent fallback would make this whole run moot), and both
# qualify.py runs completed -- *not* the CPU/GPU output diff, which is
# informational only (see the caveat printed above).
OVERALL_EXIT=0
if [[ "$CPU_EXIT" -ne 0 || "$GPU_EXIT" -ne 0 || "$GPU_ACTIVATED" -ne 0 || "$QUALIFY_CPU_EXIT" -ne 0 || "$QUALIFY_GPU_EXIT" -ne 0 ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (cpu=$CPU_EXIT gpu=$GPU_EXIT gpu_activated=$GPU_ACTIVATED qualify_cpu=$QUALIFY_CPU_EXIT qualify_gpu=$QUALIFY_GPU_EXIT) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
