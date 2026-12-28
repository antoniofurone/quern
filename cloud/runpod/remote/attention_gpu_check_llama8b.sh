#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# ../run_attention_gpu_llama8b_qualification.sh over SSH, not meant to
# be run by hand unless debugging that script). Issue #153, follow-up:
# the dense-model check so far (docs/benchmarks/gpu-attention-kernel.md)
# only covered `Qwen3-0.6B` -- this repeats the same before/after
# decode-throughput comparison on `meta-llama/Llama-3.1-8B`, the size
# the user flagged as the one that actually matters for real use (and
# the one issue #132's own lm_head remeasurement already used for a
# production-realistic dense check elsewhere in this project). Llama's
# `LayerCache`/attention call site got the same `self.matmul
# .causal_gqa_attention` wiring as Qwen3/Qwen2 in this issue's own PR
# (`src/arch/llama.rs`), so this exercises that wiring directly, not
# just Qwen3's.
#
# Gated repo: needs the local machine's own
# ~/.cache/huggingface/token scp'd in by the orchestrator as
# ~/.hf_token first (same convention as
# remote/gpu_forward_pass_check_qwen2_llama.sh).
#
# Kernel correctness and the continuous-batching concurrency check are
# NOT re-run here: both already verified on real hardware against
# Qwen3-0.6B and don't depend on which dense family calls them (the
# kernel itself is architecture-agnostic; only Qwen3's `forward_batch`
# launches it via rayon, which this script doesn't touch).
set -euo pipefail

BASE_BRANCH="${1:?usage: attention_gpu_check_llama8b.sh <base-branch> <new-branch>}"
NEW_BRANCH="${2:?usage: attention_gpu_check_llama8b.sh <base-branch> <new-branch>}"
RESULT_FILE="$HOME/quern-attention-gpu-llama8b-result.txt"
MODEL_DIR="$HOME/models/Llama-3.1-8B"
# Same repeat count as the Qwen3-0.6B check (~760 prefill tokens) --
# kept consistent so the two write-ups are comparable, not re-tuned per
# model; see that script's own comment on why 40 (not hundreds) is
# already enough to show the effect without the CPU baseline's
# single-threaded O(n^2) attention becoming the thing being measured.
LONG_PROMPT_REPEATS=40

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
  echo "== free -h =="
  free -h
} | tee "$RESULT_FILE"

if [[ ! -f "$HOME/.hf_token" ]]; then
  echo "== RESULT_MARKER exit=1 (missing ~/.hf_token -- orchestrator should have scp'd it in) ==" | tee -a "$RESULT_FILE"
  exit 1
fi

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

echo "== Downloading meta-llama/Llama-3.1-8B (gated, using ~/.hf_token; shared by both branches below) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo meta-llama/Llama-3.1-8B --out "$MODEL_DIR" --token-file "$HOME/.hf_token" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
rm -f "$HOME/.hf_token"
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

echo "== Building a long prompt ($LONG_PROMPT_REPEATS repeats) so decode starts from a large context ==" | tee -a "$RESULT_FILE"
PROMPT=""
for _ in $(seq 1 "$LONG_PROMPT_REPEATS"); do
  PROMPT="${PROMPT}The quick brown fox jumps over the lazy dog, and then runs away quickly into the forest. "
done
printf '%s' "$PROMPT" > "$HOME/long_prompt.txt"
echo "prompt chars: $(wc -c < "$HOME/long_prompt.txt")" | tee -a "$RESULT_FILE"

run_decode() {
  # $1: label (log text only), $2: binary path, $3: stdout file, $4:
  # stderr/log file. Timeout guard: an earlier run of the sibling
  # Qwen3-0.6B script hung for 9+ minutes on a too-long prompt and had
  # to be killed by hand -- this bounds that risk instead of relying on
  # watching it.
  echo "== Decode run: $1 ==" | tee -a "$RESULT_FILE"
  set +e
  timeout 1800 env QUERN_LOG_FORMAT=json "$2" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max 64 --gpu \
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
