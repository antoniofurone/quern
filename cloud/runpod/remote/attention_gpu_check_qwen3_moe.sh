#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# ../run_attention_gpu_moe_qualification.sh over SSH, not meant to be run
# by hand unless debugging that script). Issue #153, follow-up: does the
# GPU causal-GQA-attention kernel's win (confirmed on dense `Qwen3-0.6B`
# in docs/benchmarks/gpu-attention-kernel.md, ~18.6x prefill / ~4.5x
# decode) show up the same way on a much bigger MoE model, where routing
# + per-expert SwiGLU matmuls -- already running on the GPU in *both*
# branches via `gpu::Matmul`, per issue #77's own qualification -- may
# already dominate per-token cost enough that attention's share (CPU in
# $BASE_BRANCH, GPU in $NEW_BRANCH) stops being the bottleneck? Real
# question, not assumed to go either way: this only runs the decode-
# throughput comparison (kernel correctness and the continuous-batching
# concurrency check were already verified on real hardware against
# Qwen3-0.6B -- gpu::causal_gqa_attention itself doesn't change per
# model size, so there's nothing new to re-verify there).
#
# Qwen3-30B-A3B's own CPU/--gpu qualification
# (docs/benchmarks/gpu-wired-forward-pass.md) measured prefill at
# ~0.2-0.3 tok/s and decode at ~0.12-0.14 tok/s even with --gpu already
# on for matmul -- MoE's per-token cost here is large regardless of
# where attention runs, so the prompt below is deliberately much shorter
# than the 0.6B check's 40-repeat/~760-token one: enough repeats to
# exercise growing context, not so many that a single CPU-attention
# prefill call takes tens of minutes on top of an already-slow model.
#
# --max-ram-pct 20: this issue's own qualification run (RunPod,
# 2026-12-28) hit the container's cgroup memory limit (~80GB on the
# pod used) and got OOM-killed (exit 137) at the default 50% --
# issue #107 already documented this exact model needing a lower
# --max-ram-pct on a memory-constrained pod ("Qwen3-30B-A3B under
# --max-ram-pct 20 on a 62GB pod", see hw.rs's own doc comment); 20
# worked here too, leaving enough headroom for the BF16 weight file's
# own mmap'd page-cache footprint on top of the explicit decode cache.
set -euo pipefail

BASE_BRANCH="${1:?usage: attention_gpu_check_qwen3_moe.sh <base-branch> <new-branch> [hf-repo]}"
NEW_BRANCH="${2:?usage: attention_gpu_check_qwen3_moe.sh <base-branch> <new-branch> [hf-repo]}"
MODEL_REPO="${3:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
RESULT_FILE="$HOME/quern-attention-gpu-moe-result.txt"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
LONG_PROMPT_REPEATS=10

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

echo "== Cloning quern @ $NEW_BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$NEW_BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern-new"
cd "$HOME/quern-new"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== Downloading $MODEL_REPO (sharded, ~61GB -- shared by both branches below) ==" | tee -a "$RESULT_FILE"
set +e
DL_START=$(date +%s)
python3 scripts/fetch_hf_model.py --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
DL_ELAPSED=$(( $(date +%s) - DL_START ))
set -e
echo "download took ${DL_ELAPSED}s" | tee -a "$RESULT_FILE"
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== cargo build --release --features gpu (\$NEW_BRANCH) ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tail -30 | tee -a "$RESULT_FILE"
BUILD_NEW_EXIT=${PIPESTATUS[0]}
set -e

echo "== Cloning quern @ $BASE_BRANCH (for the before/after decode throughput comparison) ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BASE_BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern-base"
cd "$HOME/quern-base"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== cargo build --release --features gpu (\$BASE_BRANCH) ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tail -30 | tee -a "$RESULT_FILE"
BUILD_BASE_EXIT=${PIPESTATUS[0]}
set -e

if [[ "$BUILD_NEW_EXIT" -ne 0 || "$BUILD_BASE_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=1 (build_new=$BUILD_NEW_EXIT build_base=$BUILD_BASE_EXIT) ==" | tee -a "$RESULT_FILE"
  exit 1
fi

echo "== Building a long prompt ($LONG_PROMPT_REPEATS repeats) so decode starts from a non-trivial context ==" | tee -a "$RESULT_FILE"
PROMPT=""
for _ in $(seq 1 "$LONG_PROMPT_REPEATS"); do
  PROMPT="${PROMPT}The quick brown fox jumps over the lazy dog, and then runs away quickly into the forest. "
done
printf '%s' "$PROMPT" > "$HOME/long_prompt.txt"
echo "prompt chars: $(wc -c < "$HOME/long_prompt.txt")" | tee -a "$RESULT_FILE"

run_decode() {
  # $1: label (log text only), $2: binary path, $3: stdout file, $4:
  # stderr/log file (QUERN_LOG_FORMAT=json -> grep "generation complete").
  # Generous timeout: Qwen3-30B-A3B's own CPU/--gpu qualification
  # measured sub-1 tok/s decode even with --gpu already on for matmul.
  echo "== Decode run: $1 ==" | tee -a "$RESULT_FILE"
  set +e
  timeout 1800 env QUERN_LOG_FORMAT=json "$2" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max 16 --gpu --max-ram-pct 20 \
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

echo "== Output token diff (sanity: both branches should produce the same greedy continuation) ==" | tee -a "$RESULT_FILE"
diff /tmp/base_decode.out /tmp/new_decode.out | tee -a "$RESULT_FILE" || echo "(diff found differences -- see above)" | tee -a "$RESULT_FILE"

OVERALL_EXIT=0
if [[ "$BUILD_NEW_EXIT" -ne 0 || "$BUILD_BASE_EXIT" -ne 0 || "$BASE_DECODE_EXIT" -ne 0 || "$NEW_DECODE_EXIT" -ne 0 ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (build_new=$BUILD_NEW_EXIT build_base=$BUILD_BASE_EXIT base_decode=$BASE_DECODE_EXIT new_decode=$NEW_DECODE_EXIT) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
