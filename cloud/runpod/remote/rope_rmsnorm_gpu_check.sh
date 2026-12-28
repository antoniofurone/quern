#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# ../run_rope_rmsnorm_gpu_qualification.sh over SSH, not meant to be run
# by hand unless debugging that script). Issue #163 (part 2 of N):
# checks the new GPU RoPE/RMSNorm kernels on real hardware -- the only
# thing `cargo test --features gpu` can't confirm on a no-CUDA dev
# machine. Two checks, in order:
#
#   1. `cargo test --release --features gpu
#      gpu::tests::rmsnorm_matches_cpu_on_random_input` and
#      `gpu::tests::apply_rope_matches_cpu_on_random_input` (the latter
#      covering both plain and "llama3" frequency-rescaled RoPE).
#   2. A decode-throughput comparison between `$BASE_BRANCH` (already
#      has #153's GPU attention kernel, but RoPE/RMSNorm still run on
#      the CPU) and `$NEW_BRANCH` (adds this issue's own GPU RoPE/
#      RMSNorm kernels on top), both run with `--gpu`, on the same long
#      prompt -- same reasoning as #153's own check: RoPE/RMSNorm cost
#      scales with token count (not context length the way attention's
#      quadratic cost does), so this just needs enough tokens to make
#      the per-token CPU cost visible against the GEMM calls already on
#      the GPU in both branches.
set -euo pipefail

BASE_BRANCH="${1:?usage: rope_rmsnorm_gpu_check.sh <base-branch> <new-branch>}"
NEW_BRANCH="${2:?usage: rope_rmsnorm_gpu_check.sh <base-branch> <new-branch>}"
RESULT_FILE="$HOME/quern-rope-rmsnorm-gpu-result.txt"
MODEL_DIR="$HOME/models/Qwen3-0.6B"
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

echo "== cargo test --release --features gpu gpu::tests::rmsnorm_matches_cpu_on_random_input (on \$NEW_BRANCH, this issue's own correctness gate) ==" | tee -a "$RESULT_FILE"
set +e
cargo test --release --features gpu gpu::tests::rmsnorm_matches_cpu_on_random_input -- --nocapture 2>&1 | tee -a "$RESULT_FILE"
RMSNORM_TEST_EXIT=${PIPESTATUS[0]}
set -e

echo "== cargo test --release --features gpu gpu::tests::apply_rope_matches_cpu_on_random_input (on \$NEW_BRANCH, this issue's own correctness gate) ==" | tee -a "$RESULT_FILE"
set +e
cargo test --release --features gpu gpu::tests::apply_rope_matches_cpu_on_random_input -- --nocapture 2>&1 | tee -a "$RESULT_FILE"
ROPE_TEST_EXIT=${PIPESTATUS[0]}
set -e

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

if [[ "$RMSNORM_TEST_EXIT" -ne 0 || "$ROPE_TEST_EXIT" -ne 0 || "$BUILD_NEW_EXIT" -ne 0 || "$BUILD_BASE_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=1 (rmsnorm_test=$RMSNORM_TEST_EXIT rope_test=$ROPE_TEST_EXIT build_new=$BUILD_NEW_EXIT build_base=$BUILD_BASE_EXIT) ==" | tee -a "$RESULT_FILE"
  exit 1
fi

echo "== Building a long prompt ($LONG_PROMPT_REPEATS repeats) so decode starts from a large context ==" | tee -a "$RESULT_FILE"
PROMPT=""
for _ in $(seq 1 "$LONG_PROMPT_REPEATS"); do
  PROMPT="${PROMPT}The quick brown fox jumps over the lazy dog, and then runs away quickly into the forest. "
done
printf '%s' "$PROMPT" > "$HOME/long_prompt.txt"

run_decode() {
  # $1: label (log text only), $2: binary path, $3: stdout file, $4:
  # stderr/log file (QUERN_LOG_FORMAT=json -> grep "generation complete").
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
run_decode "$BASE_BRANCH (GPU attention, CPU RoPE/RMSNorm)" "$HOME/quern-base/target/release/quern" /tmp/base_decode.out "$HOME/base_decode.log" || BASE_DECODE_EXIT=$?
NEW_DECODE_EXIT=0
run_decode "$NEW_BRANCH (GPU attention + RoPE + RMSNorm)" "$HOME/quern-new/target/release/quern" /tmp/new_decode.out "$HOME/new_decode.log" || NEW_DECODE_EXIT=$?

echo "== Output token diff (sanity: both branches should produce the same greedy continuation) ==" | tee -a "$RESULT_FILE"
diff /tmp/base_decode.out /tmp/new_decode.out | tee -a "$RESULT_FILE" || echo "(diff found differences -- see above)" | tee -a "$RESULT_FILE"

OVERALL_EXIT=0
if [[ "$RMSNORM_TEST_EXIT" -ne 0 || "$ROPE_TEST_EXIT" -ne 0 || "$BUILD_NEW_EXIT" -ne 0 || "$BUILD_BASE_EXIT" -ne 0 || "$BASE_DECODE_EXIT" -ne 0 || "$NEW_DECODE_EXIT" -ne 0 ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (rmsnorm_test=$RMSNORM_TEST_EXIT rope_test=$ROPE_TEST_EXIT build_new=$BUILD_NEW_EXIT build_base=$BUILD_BASE_EXIT base_decode=$BASE_DECODE_EXIT new_decode=$NEW_DECODE_EXIT) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
