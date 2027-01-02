#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_mxfp4_e2e_validate_qualification.sh over SSH).
#
# Issue #134 point 3 step 1's own "fermata successiva": the decode math
# (weights/mxfp4.rs) was already verified byte-exact against real
# checkpoint data, and the loader wiring (arch/gpt_oss.rs) was reviewed
# and fixed (commits ab4227d, ed289ac) -- but `openai/gpt-oss-20b`
# itself (the real MXFP4 checkpoint) has never actually been loaded and
# run end to end until this script. Agreed scope for this run: same
# tokens, compare logits in both prefill and decode against a
# reference, no --quantize, and no QUERN_GPT_OSS_BF16_NATIVE_GEMM (so
# this doesn't mix two separate numeric changes into one comparison).
#
# Reference = this same quern binary loading
# unsloth/gpt-oss-20b-BF16 (the already-dequantized mirror, itself
# already checked against the real `transformers` library by
# gpt_oss_reference_logits.sh) -- not a second run of `transformers`
# against the real MXFP4 checkpoint directly, which would also be a
# valid reference but a much slower one (~84GB of f32 weights on CPU)
# for a check whose own formula was already verified byte-exact against
# real checkpoint data before any of this loader work started (see
# weights/mxfp4.rs's own module doc comment). This run's own job is
# narrower: confirm the *loader and forward-pass wiring* feeds those
# already-verified per-expert values into the right places during a
# real generation, not re-verify the dequantization formula itself.
#
# Uses --gpu (not CPU-only): an MXFP4-backed expert's F32 decode
# happens fresh on every *cache miss*, but once decoded it's cached on
# the GPU's own F32 weight cache exactly like any other expert tensor
# (`expert_tensor_row`'s output feeds the same `f32_w` closure
# `matmul_wt_cached_bf16_or_f32` already caches) -- repeat token steps
# hit that cache instead of re-decoding. This is still a reference
# path, not a performance one: weights get expanded and cached as F32
# on the GPU exactly as before, so no VRAM-residency benefit from
# MXFP4 is expected yet (that's point 3 step 2, a real GPU kernel
# consuming `blocks`/`scales` directly -- not started).
set -euo pipefail

BRANCH="${1:?usage: gpt_oss_mxfp4_e2e_validate.sh <branch-or-commit>}"
REF_REPO="unsloth/gpt-oss-20b-BF16"
MXFP4_REPO="openai/gpt-oss-20b"
REF_DIR="$HOME/models/$(basename "$REF_REPO")"
MXFP4_DIR="$HOME/models/$(basename "$MXFP4_REPO")"
RESULT_FILE="$HOME/quern-gpt-oss-mxfp4-e2e-result.txt"

PROMPTS=(
  "Tell me a short fact about the planet Mars."
  "What is the capital of Japan?"
  "Explain photosynthesis in one sentence."
  "Write a haiku about the ocean."
)
MAX_TOKENS=12

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== gpt-oss MXFP4 end-to-end validation: branch=$BRANCH =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
  echo "== free -h =="
  free -h
  echo "== df -h \$HOME =="
  df -h "$HOME"
} | tee "$RESULT_FILE"

echo "== Checking for cuBLAS runtime (matches quern's pinned cuda-12000 feature) ==" | tee -a "$RESULT_FILE"
if ldconfig -p | grep -q libcublas.so; then
  echo "libcublas.so already present -- skipping install" | tee -a "$RESULT_FILE"
else
  distro_codename="$(. /etc/os-release && echo "${VERSION_ID}" | tr -d '.')"
  KEYRING_DEB="cuda-keyring_1.1-1_all.deb"
  curl -fsSL -o "/tmp/$KEYRING_DEB" \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${distro_codename}/x86_64/$KEYRING_DEB"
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
(cd "$HOME/quern" && git rev-parse HEAD) | tee -a "$RESULT_FILE"

echo "== cargo build --release --features gpu ==" | tee -a "$RESULT_FILE"
set +e
(cd "$HOME/quern" && cargo build --release --features gpu) 2>&1 | tail -20 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi

echo "== Downloading $REF_REPO (BF16 mirror, reference, ~38GB) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$REF_REPO" --out "$REF_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (reference model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== Downloading $MXFP4_REPO (real MXFP4 checkpoint, smaller -- 4-bit experts) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MXFP4_REPO" --out "$MXFP4_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (MXFP4 model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

QUERN_BIN="$HOME/quern/target/release/quern"

echo "" | tee -a "$RESULT_FILE"
echo "== Logit-level correctness: $MXFP4_REPO vs $REF_REPO, $MAX_TOKENS tokens/prompt, --gpu, no BF16-native, no --quantize ==" | tee -a "$RESULT_FILE"
for idx in "${!PROMPTS[@]}"; do
  prompt="${PROMPTS[$idx]}"
  dump_ref="$HOME/quern-logits-ref-$idx.bin"
  dump_mxfp4="$HOME/quern-logits-mxfp4-$idx.bin"
  echo "-- prompt $idx: $prompt --" | tee -a "$RESULT_FILE"

  env QUERN_LOG_FORMAT=json QUERN_DUMP_LOGITS="$dump_ref" \
    "$QUERN_BIN" --model-dir "$REF_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --gpu "$prompt" \
    </dev/null >"$HOME/quern-mxfp4-e2e-ref-$idx.log" 2>&1
  env QUERN_LOG_FORMAT=json QUERN_DUMP_LOGITS="$dump_mxfp4" \
    "$QUERN_BIN" --model-dir "$MXFP4_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --gpu "$prompt" \
    </dev/null >"$HOME/quern-mxfp4-e2e-mxfp4-$idx.log" 2>&1

  python3 "$HOME/quern/cloud/runpod/remote/analyze_gpt_oss_logit_diff.py" "$dump_ref" "$dump_mxfp4" "prompt $idx" | tee -a "$RESULT_FILE"
  rm -f "$dump_ref" "$dump_mxfp4"
done

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
exit 0
