#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen2_llama_gpu_qualification.sh over SSH, not meant to be run by
# hand unless debugging that script). Same question as
# gpu_forward_pass_check.sh (issue #77) -- does --gpu produce the same
# tokens as the CPU path, and does it actually activate -- but for
# issue #85's two newly-GPU-wired dense families, Qwen2.5-0.5B (ungated)
# and Llama-3.2-1B (gated, needs an HF token: the orchestrator scp's the
# local machine's own ~/.cache/huggingface/token to ~/.hf_token on this
# pod over the already-authenticated SSH connection, read below via
# fetch_hf_model.py's own --token-file flag and removed once used --
# never put on a command line/in the environment, where `ps` or a
# shell-history write could expose it, and never echoed or written to
# RESULT_FILE below). The CLI correctness/activation check runs against
# the base `Llama-3.2-1B` repo (raw completion, no chat_template needed);
# the qualify.py quality battery below runs `quern serve`, which does
# need one, so it downloads and uses `Llama-3.2-1B-Instruct` instead --
# confirmed the hard way, by first trying the base repo and watching
# `quern serve` refuse to start with exactly the error message issue
# #54 added for this.
#
# Also answers a second, independent question for issue #85: is
# --quantize (a RAM optimization, not a speed one -- see the README's
# own note on why: int8 storage, dequantized back to f32 on every
# access, no SIMD) actually slower than the default BF16 weight-cache
# path once --gpu is active, or does the dequant cost wash out against
# GPU matmul time? Measured on Qwen2.5-0.5B only, both configs with
# --gpu, via the "generation complete" throughput line QUERN_LOG_FORMAT
# =json already emits.
#
# And a third: does --gpu still correctly activate and produce sane
# output on a larger, more production-realistic Llama checkpoint than
# 1B, not just the smallest one? Llama-3.1-8B (gated, same token as
# Llama-3.2-1B) gets the same CPU-vs-GPU correctness/activation check as
# the two models above, but *not* the full qualify.py battery -- skipped
# here deliberately to bound this pod's billed time; see this run's
# writeup in docs/benchmarks/ for that tradeoff spelled out.
#
# Same cuBLAS-runtime-presence / Rust-toolchain setup as
# gpu_matmul_check.sh/gpu_forward_pass_check.sh (see those files' own
# comments for why each step is there).
set -euo pipefail

BRANCH="${1:?usage: gpu_forward_pass_check_qwen2_llama.sh <git-branch-or-commit>}"
RESULT_FILE="$HOME/quern-gpu-forward-pass-qwen2-llama-result.txt"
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

echo "== Downloading Qwen2.5-0.5B (ungated, no token needed) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo Qwen/Qwen2.5-0.5B --out models/Qwen2.5-0.5B 2>&1 | tee -a "$RESULT_FILE"
QWEN2_FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$QWEN2_FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$QWEN2_FETCH_EXIT (Qwen2.5-0.5B download failed) ==" | tee -a "$RESULT_FILE"
  exit "$QWEN2_FETCH_EXIT"
fi

echo "== Downloading Llama-3.2-1B (gated -- using ~/.hf_token, scp'd in by the orchestrator, not logged) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo meta-llama/Llama-3.2-1B --out models/Llama-3.2-1B --token-file "$HOME/.hf_token" 2>&1 | tee -a "$RESULT_FILE"
LLAMA_FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$LLAMA_FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$LLAMA_FETCH_EXIT (Llama-3.2-1B download failed -- check the token was forwarded and has accepted the license) ==" | tee -a "$RESULT_FILE"
  exit "$LLAMA_FETCH_EXIT"
fi

echo "== Downloading Llama-3.2-1B-Instruct (gated, same license as the base repo -- quern serve/qualify.py need a real chat_template, which the base repo doesn't publish) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo meta-llama/Llama-3.2-1B-Instruct --out models/Llama-3.2-1B-Instruct --token-file "$HOME/.hf_token" 2>&1 | tee -a "$RESULT_FILE"
LLAMA_INSTRUCT_FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$LLAMA_INSTRUCT_FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$LLAMA_INSTRUCT_FETCH_EXIT (Llama-3.2-1B-Instruct download failed) ==" | tee -a "$RESULT_FILE"
  exit "$LLAMA_INSTRUCT_FETCH_EXIT"
fi

echo "== Downloading Llama-3.1-8B (gated, larger production-realistic cut -- issue #85) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo meta-llama/Llama-3.1-8B --out models/Llama-3.1-8B --token-file "$HOME/.hf_token" 2>&1 | tee -a "$RESULT_FILE"
LLAMA8B_FETCH_EXIT=${PIPESTATUS[0]}
set -e
rm -f "$HOME/.hf_token"
LLAMA8B_AVAILABLE=1
if [[ "$LLAMA8B_FETCH_EXIT" -ne 0 ]]; then
  # Non-fatal on purpose: Meta's gated repos (unlike Qwen's/Llama-3.2's)
  # can run license acceptance through a manual review queue, not an
  # instant grant -- a 403 here doesn't mean the setup is broken, just
  # that the grant hasn't landed yet. This was a "also test a larger
  # cut if convenient" addition to issue #85, not its core scope, so it
  # degrades to "skipped" rather than failing the whole qualification
  # run (and the pod it's billed by) over an access grant outside this
  # project's control.
  echo "== Llama-3.1-8B download failed (exit=$LLAMA8B_FETCH_EXIT) -- skipping its qualification below, not aborting the run. See this file's own doc comment: Meta's access grant for this repo may not have propagated yet. ==" | tee -a "$RESULT_FILE"
  LLAMA8B_AVAILABLE=0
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
  # $1: label, $2: model dir, $3: extra quern flags, $4: stdout file,
  # $5: stderr/log file. QUERN_LOG_FORMAT=json so the "generation
  # complete" line (prefill/decode tokens-per-sec) can be parsed back
  # out, same convention as scripts/bench.py and
  # gpu_forward_pass_check.sh.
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
    echo "WARNING ($1): 'GPU active for matmul' not found -- may have silently fallen back to CPU, see gpu::Matmul::new's own warn! calls for why" | tee -a "$RESULT_FILE"
    return 1
  fi
}

diff_cpu_gpu() {
  # $1: label, $2: cpu stdout, $3: gpu stdout
  echo "== Token-for-token diff ($1, CPU vs --gpu) ==" | tee -a "$RESULT_FILE"
  echo "Not necessarily an exact match: cuBLAS and the CPU/rayon path accumulate" | tee -a "$RESULT_FILE"
  echo "floating-point sums in a different order -- see gpu_forward_pass_check.sh's" | tee -a "$RESULT_FILE"
  echo "own comment for the full caveat. Recorded as information, not pass/fail." | tee -a "$RESULT_FILE"
  if diff -u "$2" "$3" | tee -a "$RESULT_FILE"; then
    echo "MATCH ($1): --gpu produced byte-identical output to CPU" | tee -a "$RESULT_FILE"
  else
    echo "DIVERGED ($1): see diff above" | tee -a "$RESULT_FILE"
  fi
}

# --- Qwen2.5-0.5B: CPU vs --gpu qualification ---
QWEN2_CPU_EXIT=0
run_cli "Qwen2.5-0.5B CPU" models/Qwen2.5-0.5B "" /tmp/qwen2_cpu.out /tmp/qwen2_cpu.log || QWEN2_CPU_EXIT=$?
QWEN2_GPU_EXIT=0
run_cli "Qwen2.5-0.5B --gpu" models/Qwen2.5-0.5B "--gpu" /tmp/qwen2_gpu.out /tmp/qwen2_gpu.log || QWEN2_GPU_EXIT=$?
QWEN2_GPU_ACTIVATED=0
check_gpu_activated "Qwen2.5-0.5B" /tmp/qwen2_gpu.log || QWEN2_GPU_ACTIVATED=$?
diff_cpu_gpu "Qwen2.5-0.5B" /tmp/qwen2_cpu.out /tmp/qwen2_gpu.out

# --- Llama-3.2-1B: CPU vs --gpu qualification ---
LLAMA_CPU_EXIT=0
run_cli "Llama-3.2-1B CPU" models/Llama-3.2-1B "" /tmp/llama_cpu.out /tmp/llama_cpu.log || LLAMA_CPU_EXIT=$?
LLAMA_GPU_EXIT=0
run_cli "Llama-3.2-1B --gpu" models/Llama-3.2-1B "--gpu" /tmp/llama_gpu.out /tmp/llama_gpu.log || LLAMA_GPU_EXIT=$?
LLAMA_GPU_ACTIVATED=0
check_gpu_activated "Llama-3.2-1B" /tmp/llama_gpu.log || LLAMA_GPU_ACTIVATED=$?
diff_cpu_gpu "Llama-3.2-1B" /tmp/llama_cpu.out /tmp/llama_gpu.out

# --- Llama-3.1-8B: CPU vs --gpu qualification, a larger production-realistic
# cut than 1B (issue #85) -- correctness/activation check only, no
# qualify.py battery here (see this file's own doc comment for why).
# Skipped entirely, not failed, if the download above didn't land. ---
LLAMA8B_CPU_EXIT=0
LLAMA8B_GPU_EXIT=0
LLAMA8B_GPU_ACTIVATED=0
if [[ "$LLAMA8B_AVAILABLE" -eq 1 ]]; then
  run_cli "Llama-3.1-8B CPU" models/Llama-3.1-8B "" /tmp/llama8b_cpu.out /tmp/llama8b_cpu.log || LLAMA8B_CPU_EXIT=$?
  run_cli "Llama-3.1-8B --gpu" models/Llama-3.1-8B "--gpu" /tmp/llama8b_gpu.out /tmp/llama8b_gpu.log || LLAMA8B_GPU_EXIT=$?
  check_gpu_activated "Llama-3.1-8B" /tmp/llama8b_gpu.log || LLAMA8B_GPU_ACTIVATED=$?
  diff_cpu_gpu "Llama-3.1-8B" /tmp/llama8b_cpu.out /tmp/llama8b_gpu.out
else
  echo "== Skipping Llama-3.1-8B CPU/--gpu qualification: download unavailable this run ==" | tee -a "$RESULT_FILE"
fi

# --- Qwen2.5-0.5B: --quantize vs default BF16 weight-cache, both with --gpu (issue #85) ---
QUANT_BF16_EXIT=0
run_cli "Qwen2.5-0.5B --gpu (BF16 cache, default)" models/Qwen2.5-0.5B "--gpu" /tmp/qwen2_bf16.out /tmp/qwen2_bf16.log || QUANT_BF16_EXIT=$?
QUANT_INT8_EXIT=0
run_cli "Qwen2.5-0.5B --gpu --quantize" models/Qwen2.5-0.5B "--gpu --quantize" /tmp/qwen2_quant.out /tmp/qwen2_quant.log || QUANT_INT8_EXIT=$?
echo "== --quantize vs BF16 decode throughput (Qwen2.5-0.5B, both --gpu) ==" | tee -a "$RESULT_FILE"
echo "BF16 (default):" | tee -a "$RESULT_FILE"
grep '"generation complete"' /tmp/qwen2_bf16.log | tail -1 | tee -a "$RESULT_FILE"
echo "--quantize:" | tee -a "$RESULT_FILE"
grep '"generation complete"' /tmp/qwen2_quant.log | tail -1 | tee -a "$RESULT_FILE"

run_qualify() {
  # $1: label, $2: model dir, $3: extra qualify.py flags, $4: output JSON path
  echo "== qualify.py: $1 ==" | tee -a "$RESULT_FILE"
  set +e
  python3 scripts/qualify.py --model-dir "$2" --port 8099 $3 --out "$4" 2>&1 | tee -a "$RESULT_FILE"
  local exit_code=${PIPESTATUS[0]}
  set -e
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  return "$exit_code"
}

QUALIFY_QWEN2_CPU_EXIT=0
run_qualify "Qwen2.5-0.5B CPU" models/Qwen2.5-0.5B "" "$HOME/quern-qualify-qwen2-cpu.json" || QUALIFY_QWEN2_CPU_EXIT=$?
QUALIFY_QWEN2_GPU_EXIT=0
run_qualify "Qwen2.5-0.5B --gpu" models/Qwen2.5-0.5B "--gpu" "$HOME/quern-qualify-qwen2-gpu.json" || QUALIFY_QWEN2_GPU_EXIT=$?
QUALIFY_QWEN2_QUANT_EXIT=0
run_qualify "Qwen2.5-0.5B --gpu --quantize" models/Qwen2.5-0.5B "--gpu --quantize" "$HOME/quern-qualify-qwen2-quantize.json" || QUALIFY_QWEN2_QUANT_EXIT=$?
QUALIFY_LLAMA_CPU_EXIT=0
run_qualify "Llama-3.2-1B-Instruct CPU" models/Llama-3.2-1B-Instruct "" "$HOME/quern-qualify-llama-cpu.json" || QUALIFY_LLAMA_CPU_EXIT=$?
QUALIFY_LLAMA_GPU_EXIT=0
run_qualify "Llama-3.2-1B-Instruct --gpu" models/Llama-3.2-1B-Instruct "--gpu" "$HOME/quern-qualify-llama-gpu.json" || QUALIFY_LLAMA_GPU_EXIT=$?

# Overall pass/fail: every CLI run exited 0, both --gpu runs actually
# activated the GPU, and every qualify.py run completed -- *not* the
# CPU/GPU output diffs or the quantize-vs-BF16 timing, which are
# informational only (see their own sections above).
OVERALL_EXIT=0
if [[ "$QWEN2_CPU_EXIT" -ne 0 || "$QWEN2_GPU_EXIT" -ne 0 || "$QWEN2_GPU_ACTIVATED" -ne 0 \
   || "$LLAMA_CPU_EXIT" -ne 0 || "$LLAMA_GPU_EXIT" -ne 0 || "$LLAMA_GPU_ACTIVATED" -ne 0 \
   || "$LLAMA8B_CPU_EXIT" -ne 0 || "$LLAMA8B_GPU_EXIT" -ne 0 || "$LLAMA8B_GPU_ACTIVATED" -ne 0 \
   || "$QUANT_BF16_EXIT" -ne 0 || "$QUANT_INT8_EXIT" -ne 0 \
   || "$QUALIFY_QWEN2_CPU_EXIT" -ne 0 || "$QUALIFY_QWEN2_GPU_EXIT" -ne 0 || "$QUALIFY_QWEN2_QUANT_EXIT" -ne 0 \
   || "$QUALIFY_LLAMA_CPU_EXIT" -ne 0 || "$QUALIFY_LLAMA_GPU_EXIT" -ne 0 ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (qwen2_cpu=$QWEN2_CPU_EXIT qwen2_gpu=$QWEN2_GPU_EXIT qwen2_gpu_activated=$QWEN2_GPU_ACTIVATED llama_cpu=$LLAMA_CPU_EXIT llama_gpu=$LLAMA_GPU_EXIT llama_gpu_activated=$LLAMA_GPU_ACTIVATED llama8b_cpu=$LLAMA8B_CPU_EXIT llama8b_gpu=$LLAMA8B_GPU_EXIT llama8b_gpu_activated=$LLAMA8B_GPU_ACTIVATED quant_bf16=$QUANT_BF16_EXIT quant_int8=$QUANT_INT8_EXIT) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
