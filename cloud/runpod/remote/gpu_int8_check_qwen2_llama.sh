#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen2_llama_int8_gpu_qualification.sh over SSH, not meant to be
# run by hand unless debugging that script). Issue #118's own
# real-hardware verification: uploading the existing per-row int8
# weights to the GPU and widening them on-device, instead of today's
# plain f32 weight cache fed by a full host-side
# QuantizedTensor::dequantize on every call (the cause of the 3.3-3.7x
# --gpu --quantize slowdown gpu-wired-forward-pass-qwen2-llama.md
# measured on Qwen2.5-0.5B).
#
# Two checks, cheapest first:
# 1. `cargo test --release --features gpu` -- this pod is the first
#    real CUDA device every int8-path test in gpu.rs has ever actually
#    run on (see that file's own module doc comment on why a no-GPU
#    dev machine can only confirm these compile, never that they pass).
#    Catches a real-hardware bug (a cuBLAS constraint, a budget-sharing
#    mistake between the now-three caches) before spending any more
#    time/money on the throughput runs below -- same "verify every
#    assumption before designing around it" discipline #111's own three
#    real-hardware bugs forced.
# 2. CLI throughput: --gpu (BF16, default) vs --gpu --quantize, on
#    Qwen2.5-0.5B (ungated) and Llama-3.1-8B-Instruct (gated, best-effort --
#    same non-fatal-on-403 posture as #85's own qualification, since
#    Meta's access grant can lag) -- the actual "did this close the
#    gap" measurement, on a model size #85's own large-cut addition
#    showed amortizes fixed per-call overhead differently than the
#    smallest model does.
set -euo pipefail

BRANCH="${1:?usage: gpu_int8_check_qwen2_llama.sh <git-branch-or-commit>}"
RESULT_FILE="$HOME/quern-gpu-int8-result.txt"
PROMPT="Explain in one sentence why the sky is blue."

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

echo "== Cloning quern @ $BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern"
cd "$HOME/quern"
git rev-parse HEAD | tee -a "$RESULT_FILE"

command -v python3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3; }

echo "== cargo build --release --features gpu ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi

echo "== cargo test --release --features gpu (first real-device run of every gpu.rs int8 test) ==" | tee -a "$RESULT_FILE"
set +e
cargo test --release --features gpu 2>&1 | tee -a "$RESULT_FILE"
TEST_EXIT=${PIPESTATUS[0]}
set -e
echo "test_exit=$TEST_EXIT" | tee -a "$RESULT_FILE"

echo "== Downloading Qwen2.5-0.5B (ungated, no token needed) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo Qwen/Qwen2.5-0.5B --out models/Qwen2.5-0.5B 2>&1 | tee -a "$RESULT_FILE"
QWEN2_FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$QWEN2_FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$QWEN2_FETCH_EXIT (Qwen2.5-0.5B download failed) ==" | tee -a "$RESULT_FILE"
  exit "$QWEN2_FETCH_EXIT"
fi

echo "== Downloading Llama-3.1-8B-Instruct (gated -- using ~/.hf_token, scp'd in by the orchestrator, not logged) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo meta-llama/Llama-3.1-8B-Instruct --out models/Llama-3.1-8B-Instruct --token-file "$HOME/.hf_token" 2>&1 | tee -a "$RESULT_FILE"
LLAMA8B_FETCH_EXIT=${PIPESTATUS[0]}
set -e
rm -f "$HOME/.hf_token"
LLAMA8B_AVAILABLE=1
if [[ "$LLAMA8B_FETCH_EXIT" -ne 0 ]]; then
  # Non-fatal on purpose, same reasoning as #85's own qualification
  # script: Meta's access grant can lag behind the license acceptance.
  echo "== Llama-3.1-8B-Instruct download failed (exit=$LLAMA8B_FETCH_EXIT) -- skipping its throughput comparison below, not aborting the run. ==" | tee -a "$RESULT_FILE"
  LLAMA8B_AVAILABLE=0
fi

run_cli() {
  # $1: label, $2: model dir, $3: extra quern flags, $4: stdout file,
  # $5: stderr/log file. QUERN_LOG_FORMAT=json so the "generation
  # complete" line (prefill/decode tokens-per-sec) can be parsed back
  # out, same convention as scripts/bench.py and this project's other
  # gpu_forward_pass_check*.sh scripts.
  echo "== CLI run: $1 ==" | tee -a "$RESULT_FILE"
  set +e
  # shellcheck disable=SC2086
  QUERN_LOG_FORMAT=json ./target/release/quern --model-dir "$2" \
    --seed 42 --temp 0 --max 64 $3 "$PROMPT" >"$4" 2>"$5"
  local exit_code=$?
  set -e
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  cat "$4" | tee -a "$RESULT_FILE"
  grep '"generation complete"' "$5" | tail -1 | tee -a "$RESULT_FILE" || echo "(no 'generation complete' line found)" | tee -a "$RESULT_FILE"
  return "$exit_code"
}

check_gpu_activated() {
  # $1: label, $2: log file to check
  if grep -qi "GPU active for matmul" "$2"; then
    echo "CONFIRMED ($1): --gpu run logged 'GPU active for matmul (cuBLAS)'" | tee -a "$RESULT_FILE"
    return 0
  else
    echo "WARNING ($1): 'GPU active for matmul' not found -- may have silently fallen back to CPU" | tee -a "$RESULT_FILE"
    return 1
  fi
}

diff_outputs() {
  # $1: label, $2: file a, $3: file b -- informational only, same
  # posture as this project's other CPU-vs-GPU diffs: cuBLAS and the
  # CPU/rayon path accumulate floating-point sums in a different order,
  # so an exact match isn't the bar, sane/coherent output is.
  echo "== Token-for-token diff ($1) ==" | tee -a "$RESULT_FILE"
  if diff -u "$2" "$3" | tee -a "$RESULT_FILE"; then
    echo "MATCH ($1): byte-identical" | tee -a "$RESULT_FILE"
  else
    echo "DIVERGED ($1): see diff above (informational only, see this script's own comment)" | tee -a "$RESULT_FILE"
  fi
}

# --- Qwen2.5-0.5B: --gpu (BF16, default) vs --gpu --quantize ---
QWEN2_BF16_EXIT=0
run_cli "Qwen2.5-0.5B --gpu (BF16 cache, default)" models/Qwen2.5-0.5B "--gpu" /tmp/qwen2_bf16.out /tmp/qwen2_bf16.log || QWEN2_BF16_EXIT=$?
QWEN2_BF16_ACTIVATED=0
check_gpu_activated "Qwen2.5-0.5B BF16" /tmp/qwen2_bf16.log || QWEN2_BF16_ACTIVATED=$?
QWEN2_QUANT_EXIT=0
run_cli "Qwen2.5-0.5B --gpu --quantize" models/Qwen2.5-0.5B "--gpu --quantize" /tmp/qwen2_quant.out /tmp/qwen2_quant.log || QWEN2_QUANT_EXIT=$?
QWEN2_QUANT_ACTIVATED=0
check_gpu_activated "Qwen2.5-0.5B --quantize" /tmp/qwen2_quant.log || QWEN2_QUANT_ACTIVATED=$?
diff_outputs "Qwen2.5-0.5B BF16 vs --quantize" /tmp/qwen2_bf16.out /tmp/qwen2_quant.out
echo "== Qwen2.5-0.5B: BF16 vs --quantize decode throughput (both --gpu) ==" | tee -a "$RESULT_FILE"
echo "BF16 (default):" | tee -a "$RESULT_FILE"
grep '"generation complete"' /tmp/qwen2_bf16.log | tail -1 | tee -a "$RESULT_FILE"
echo "--quantize (issue #118):" | tee -a "$RESULT_FILE"
grep '"generation complete"' /tmp/qwen2_quant.log | tail -1 | tee -a "$RESULT_FILE"

# --- Llama-3.1-8B-Instruct: same comparison, a larger production-realistic cut
# (#85's own addition) -- skipped entirely, not failed, if the gated
# download above didn't land. ---
LLAMA8B_BF16_EXIT=0
LLAMA8B_BF16_ACTIVATED=0
LLAMA8B_QUANT_EXIT=0
LLAMA8B_QUANT_ACTIVATED=0
if [[ "$LLAMA8B_AVAILABLE" -eq 1 ]]; then
  run_cli "Llama-3.1-8B-Instruct --gpu (BF16 cache, default)" models/Llama-3.1-8B-Instruct "--gpu" /tmp/llama8b_bf16.out /tmp/llama8b_bf16.log || LLAMA8B_BF16_EXIT=$?
  check_gpu_activated "Llama-3.1-8B-Instruct BF16" /tmp/llama8b_bf16.log || LLAMA8B_BF16_ACTIVATED=$?
  run_cli "Llama-3.1-8B-Instruct --gpu --quantize" models/Llama-3.1-8B-Instruct "--gpu --quantize" /tmp/llama8b_quant.out /tmp/llama8b_quant.log || LLAMA8B_QUANT_EXIT=$?
  check_gpu_activated "Llama-3.1-8B-Instruct --quantize" /tmp/llama8b_quant.log || LLAMA8B_QUANT_ACTIVATED=$?
  diff_outputs "Llama-3.1-8B-Instruct BF16 vs --quantize" /tmp/llama8b_bf16.out /tmp/llama8b_quant.out
  echo "== Llama-3.1-8B-Instruct: BF16 vs --quantize decode throughput (both --gpu) ==" | tee -a "$RESULT_FILE"
  echo "BF16 (default):" | tee -a "$RESULT_FILE"
  grep '"generation complete"' /tmp/llama8b_bf16.log | tail -1 | tee -a "$RESULT_FILE"
  echo "--quantize (issue #118):" | tee -a "$RESULT_FILE"
  grep '"generation complete"' /tmp/llama8b_quant.log | tail -1 | tee -a "$RESULT_FILE"
else
  echo "== Skipping Llama-3.1-8B-Instruct BF16/--quantize comparison: download unavailable this run ==" | tee -a "$RESULT_FILE"
fi

# Overall pass/fail: the real-device test suite passed, every CLI run
# exited 0, and every --gpu run actually activated the GPU -- *not* the
# output diffs or the quantize-vs-BF16 timing, which are informational.
OVERALL_EXIT=0
if [[ "$TEST_EXIT" -ne 0 \
   || "$QWEN2_BF16_EXIT" -ne 0 || "$QWEN2_BF16_ACTIVATED" -ne 0 \
   || "$QWEN2_QUANT_EXIT" -ne 0 || "$QWEN2_QUANT_ACTIVATED" -ne 0 \
   || "$LLAMA8B_BF16_EXIT" -ne 0 || "$LLAMA8B_BF16_ACTIVATED" -ne 0 \
   || "$LLAMA8B_QUANT_EXIT" -ne 0 || "$LLAMA8B_QUANT_ACTIVATED" -ne 0 ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (test=$TEST_EXIT qwen2_bf16=$QWEN2_BF16_EXIT/$QWEN2_BF16_ACTIVATED qwen2_quant=$QWEN2_QUANT_EXIT/$QWEN2_QUANT_ACTIVATED llama8b_available=$LLAMA8B_AVAILABLE llama8b_bf16=$LLAMA8B_BF16_EXIT/$LLAMA8B_BF16_ACTIVATED llama8b_quant=$LLAMA8B_QUANT_EXIT/$LLAMA8B_QUANT_ACTIVATED) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
