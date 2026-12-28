#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# ../run_attention_gpu_qualification.sh over SSH, not meant to be run by
# hand unless debugging that script). Issue #153: checks the new GPU
# causal-GQA-attention kernel on real hardware -- the only thing
# `cargo test --features gpu` can't confirm on a no-CUDA dev machine.
# Three checks, in order:
#
#   1. `cargo test --release --features gpu gpu::` -- every GPU unit
#      test, including `causal_gqa_attention_matches_cpu_on_random_input`
#      (GQA/MQA/plain-MHA, prefill + incremental decode).
#   2. A decode-throughput comparison between `$BASE_BRANCH` and
#      `$NEW_BRANCH`, both run with `--gpu`, on the *same* long prompt --
#      `$BASE_BRANCH` still runs attention on the CPU even under `--gpu`
#      (that's #153's whole premise), `$NEW_BRANCH` runs it on the new
#      kernel. The prompt is long on purpose: attention cost grows with
#      context length, so this is where the two should actually diverge,
#      not at a short prompt where matmul dominates either way.
#   3. A `--continuous-batching` smoke check against `$NEW_BRANCH`
#      specifically on Qwen3 -- the one family whose attention call site
#      (`forward_batch`'s per-item `par_iter_mut`) now launches the new
#      kernel concurrently across batched items, the first time a
#      non-cuBLAS kernel in this codebase is exercised that way (see
#      `gpu.rs`'s own doc comment). Two concurrent requests, not a load
#      test -- this is a correctness/stability check, not a throughput one.
set -euo pipefail

BASE_BRANCH="${1:?usage: attention_gpu_check.sh <base-branch> <new-branch>}"
NEW_BRANCH="${2:?usage: attention_gpu_check.sh <base-branch> <new-branch>}"
RESULT_FILE="$HOME/quern-attention-gpu-result.txt"
MODEL_DIR="$HOME/models/Qwen3-0.6B"
# 40 repeats -> ~760 prefill tokens on Qwen3-0.6B (confirmed directly,
# RunPod, 2026-12-28). *Not* 300+ as an earlier version of this script
# tried: `ops::causal_gqa_attention` (the CPU path, what `$BASE_BRANCH`
# still runs under `--gpu`) has no rayon parallelism at all (see
# `qwen3.rs`'s own comment on this -- only `matmul`/`matmul_wt` do), so
# it runs on a single core; at ~6000 prefill tokens that single-threaded
# O(context^2) loop didn't finish in any reasonable time and had to be
# killed by hand. 40 repeats is still long enough to show the point
# (attention cost grows with context) without burning pod-minutes on
# the baseline`s own slowness being the thing measured.
LONG_PROMPT_REPEATS=40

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

echo "== Cloning quern @ $NEW_BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$NEW_BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern-new"
cd "$HOME/quern-new"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== Downloading Qwen3-0.6B (ungated, no token needed; shared by both branches below) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo Qwen/Qwen3-0.6B --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== cargo test --release --features gpu gpu::causal_gqa_attention (on \$NEW_BRANCH, this issue's own correctness gate) ==" | tee -a "$RESULT_FILE"
set +e
cargo test --release --features gpu gpu::tests::causal_gqa_attention -- --nocapture 2>&1 | tee -a "$RESULT_FILE"
TEST_EXIT=${PIPESTATUS[0]}
set -e

# The *whole* gpu:: suite too, but informational only, never gating this
# script's own exit code: f32_and_bf16_weight_caches_share_one_live_vram_budget
# and f32_bf16_and_int8_weight_caches_share_one_live_vram_budget (both
# pre-existing, unrelated to attention) were found flaky on real
# hardware during this issue's own qualification (RunPod, 2026-12-28) --
# two mem_get_info() calls milliseconds apart disagreeing by a handful
# of bytes on free VRAM, reproduced with --test-threads=1 too, so not a
# scheduling race this script could fix by serializing. Logged here so a
# real regression elsewhere in gpu:: is still visible, without blocking
# the decode comparison and continuous-batching check below over a
# flake neither of them has anything to do with.
echo "== cargo test --release --features gpu gpu:: (informational only, see comment above -- not gating) ==" | tee -a "$RESULT_FILE"
set +e
cargo test --release --features gpu gpu:: -- --nocapture 2>&1 | tee -a "$RESULT_FILE"
set -e

echo "== cargo build --release --features gpu (\$NEW_BRANCH) ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tee -a "$RESULT_FILE"
BUILD_NEW_EXIT=${PIPESTATUS[0]}
set -e

echo "== Cloning quern @ $BASE_BRANCH (for the before/after decode throughput comparison) ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BASE_BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern-base"
cd "$HOME/quern-base"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== cargo build --release --features gpu (\$BASE_BRANCH) ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tee -a "$RESULT_FILE"
BUILD_BASE_EXIT=${PIPESTATUS[0]}
set -e

if [[ "$TEST_EXIT" -ne 0 || "$BUILD_NEW_EXIT" -ne 0 || "$BUILD_BASE_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=1 (test=$TEST_EXIT build_new=$BUILD_NEW_EXIT build_base=$BUILD_BASE_EXIT) ==" | tee -a "$RESULT_FILE"
  exit 1
fi

echo "== Building a long prompt ($LONG_PROMPT_REPEATS repeats) so decode starts from a large context ==" | tee -a "$RESULT_FILE"
PROMPT=""
for _ in $(seq 1 "$LONG_PROMPT_REPEATS"); do
  PROMPT="${PROMPT}The quick brown fox jumps over the lazy dog, and then runs away quickly into the forest. "
done
printf '%s' "$PROMPT" > "$HOME/long_prompt.txt"

run_decode() {
  # $1: label (used only in log text), $2: binary path, $3: stdout file,
  # $4: stderr/log file (QUERN_LOG_FORMAT=json so the "generation
  # complete" line, with decode_tokens_per_sec/context_len, can be
  # grepped back out -- same convention as scripts/bench.py).
  echo "== Decode run: $1 ==" | tee -a "$RESULT_FILE"
  set +e
  QUERN_LOG_FORMAT=json "$2" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max 64 --gpu \
    "$(cat "$HOME/long_prompt.txt")" >"$3" 2>"$4"
  local exit_code=$?
  set -e
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  grep '"generation complete"' "$4" | tail -1 | tee -a "$RESULT_FILE" || echo "(no 'generation complete' line found)" | tee -a "$RESULT_FILE"
  return "$exit_code"
}

BASE_DECODE_EXIT=0
run_decode "$BASE_BRANCH (CPU attention even under --gpu)" "$HOME/quern-base/target/release/quern" /tmp/base_decode.out "$HOME/base_decode.log" || BASE_DECODE_EXIT=$?
NEW_DECODE_EXIT=0
run_decode "$NEW_BRANCH (GPU attention kernel)" "$HOME/quern-new/target/release/quern" /tmp/new_decode.out "$HOME/new_decode.log" || NEW_DECODE_EXIT=$?

echo "== Continuous-batching smoke check (\$NEW_BRANCH, Qwen3's forward_batch -- the new concurrent-kernel-launch path) ==" | tee -a "$RESULT_FILE"
cd "$HOME/quern-new"
nohup ./target/release/quern serve --model-dir "$MODEL_DIR" --gpu --continuous-batching --max-concurrent 4 --port 8099 > "$HOME/quern-serve.log" 2>&1 &
SERVE_PID=$!
SERVER_READY=1
for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:8099/health" >/dev/null 2>&1; then
    SERVER_READY=0
    break
  fi
  sleep 1
done

CONCURRENT_EXIT=1
if [[ "$SERVER_READY" -eq 0 ]]; then
  echo "server healthy, firing 2 concurrent chat completions" | tee -a "$RESULT_FILE"
  set +e
  curl -sf -X POST "http://127.0.0.1:8099/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Count from 1 to 20."}],"max_tokens":40}' >/tmp/concurrent1.json 2>"$HOME/concurrent1.log" &
  C1=$!
  curl -sf -X POST "http://127.0.0.1:8099/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Name three colors."}],"max_tokens":40}' >/tmp/concurrent2.json 2>"$HOME/concurrent2.log" &
  C2=$!
  wait "$C1"; C1_EXIT=$?
  wait "$C2"; C2_EXIT=$?
  set -e
  if [[ "$C1_EXIT" -eq 0 && "$C2_EXIT" -eq 0 ]]; then
    CONCURRENT_EXIT=0
  fi
  echo "concurrent request 1 (exit=$C1_EXIT):" | tee -a "$RESULT_FILE"
  cat /tmp/concurrent1.json | tee -a "$RESULT_FILE"
  echo | tee -a "$RESULT_FILE"
  echo "concurrent request 2 (exit=$C2_EXIT):" | tee -a "$RESULT_FILE"
  cat /tmp/concurrent2.json | tee -a "$RESULT_FILE"
else
  echo "server never became healthy:" | tee -a "$RESULT_FILE"
  cat "$HOME/quern-serve.log" | tee -a "$RESULT_FILE"
fi
kill "$SERVE_PID" 2>/dev/null || true

OVERALL_EXIT=0
if [[ "$TEST_EXIT" -ne 0 || "$BUILD_NEW_EXIT" -ne 0 || "$BUILD_BASE_EXIT" -ne 0 || "$BASE_DECODE_EXIT" -ne 0 || "$NEW_DECODE_EXIT" -ne 0 || "$CONCURRENT_EXIT" -ne 0 ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (test=$TEST_EXIT build_new=$BUILD_NEW_EXIT build_base=$BUILD_BASE_EXIT base_decode=$BASE_DECODE_EXIT new_decode=$NEW_DECODE_EXIT concurrent=$CONCURRENT_EXIT) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
