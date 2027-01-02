#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_mxfp4_native_kernel_validate_qualification.sh over SSH).
#
# Issue #134 point 3 step 2's user-agreed order: "test numerici su
# GPU, poi A/B sulla stessa 4090 con VRAM, miss e throughput" -- this
# script is the first half, the numeric comparison. It loads the real
# `openai/gpt-oss-20b` MXFP4 checkpoint twice per prompt, on the same
# RTX 4090 pod:
#   - REF:   QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL unset -- the existing
#            F32-cache fallback path, already validated end to end
#            against unsloth/gpt-oss-20b-BF16 (commits
#            2523db5/795c048).
#   - KERNEL: QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL=1 -- the new real GPU
#            kernel (commits f1681ed/db7aa05) that widens packed
#            MXFP4 blocks/scales straight to BF16 bits on the device.
#
# Both runs read from the *same* on-disk checkpoint, so this isolates
# exactly the one numeric change the kernel path introduces (BF16-
# narrowed weights and activation, same caveat as
# QUERN_GPT_OSS_BF16_NATIVE_GEMM's own) from everything else --
# unlike the earlier e2e run, which also had to cross two different
# checkpoints (MXFP4 vs its BF16 mirror) to get a reference at all.
#
# Also checks, per the user's explicit "evitare una falsa
# validazione" concern: `try_matmul_wt_batched_cached_mxfp4_native`'s
# own wrapper logs `tracing::warn!` with the text "falling back to the
# existing int8/bf16/f32 path" every time it silently falls through
# to the old path (a transient error, not "flag is off"). A logit
# match alone wouldn't distinguish "the new kernel ran and is
# correct" from "the new kernel errored every single call and the
# fallback's own already-validated path ran instead" -- so this
# script also greps the KERNEL run's own log for that exact message
# and reports whether it appears, instead of only reporting the logit
# diff.
set -euo pipefail

BRANCH="${1:?usage: gpt_oss_mxfp4_native_kernel_validate.sh <branch-or-commit>}"
MXFP4_REPO="openai/gpt-oss-20b"
MXFP4_DIR="$HOME/models/$(basename "$MXFP4_REPO")"
RESULT_FILE="$HOME/quern-gpt-oss-mxfp4-native-kernel-result.txt"

PROMPTS=(
  "Tell me a short fact about the planet Mars."
  "What is the capital of Japan?"
  "Explain photosynthesis in one sentence."
  "Write a haiku about the ocean."
)
MAX_TOKENS=12

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== gpt-oss MXFP4-native-kernel numeric validation: branch=$BRANCH =="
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

echo "== Downloading $MXFP4_REPO (real MXFP4 checkpoint) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MXFP4_REPO" --out "$MXFP4_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

QUERN_BIN="$HOME/quern/target/release/quern"
ANY_FALLBACK_SEEN=0

echo "" | tee -a "$RESULT_FILE"
echo "== Logit-level correctness: MXFP4-native kernel vs existing F32-cache fallback, same checkpoint, $MAX_TOKENS tokens/prompt, --gpu, no --quantize ==" | tee -a "$RESULT_FILE"
for idx in "${!PROMPTS[@]}"; do
  prompt="${PROMPTS[$idx]}"
  dump_ref="$HOME/quern-logits-ref-$idx.bin"
  dump_kernel="$HOME/quern-logits-kernel-$idx.bin"
  log_ref="$HOME/quern-mxfp4-native-ref-$idx.log"
  log_kernel="$HOME/quern-mxfp4-native-kernel-$idx.log"
  echo "-- prompt $idx: $prompt --" | tee -a "$RESULT_FILE"

  env QUERN_LOG_FORMAT=json QUERN_DUMP_LOGITS="$dump_ref" \
    "$QUERN_BIN" --model-dir "$MXFP4_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --gpu "$prompt" \
    </dev/null >"$log_ref" 2>&1

  env QUERN_LOG_FORMAT=json QUERN_DUMP_LOGITS="$dump_kernel" QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL=1 \
    "$QUERN_BIN" --model-dir "$MXFP4_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --gpu "$prompt" \
    </dev/null >"$log_kernel" 2>&1

  python3 "$HOME/quern/cloud/runpod/remote/analyze_gpt_oss_logit_diff.py" "$dump_ref" "$dump_kernel" "prompt $idx" | tee -a "$RESULT_FILE"

  if grep -q "falling back to the existing int8/bf16/f32 path" "$log_kernel"; then
    echo "!! prompt $idx: KERNEL run's own log shows a fallback -- the MXFP4-native kernel did NOT actually run for at least one call, so the logit match above (if any) does not validate it" | tee -a "$RESULT_FILE"
    grep "falling back to the existing int8/bf16/f32 path" "$log_kernel" | tee -a "$RESULT_FILE"
    ANY_FALLBACK_SEEN=1
  else
    echo "prompt $idx: no fallback warning in the KERNEL run's log -- the MXFP4-native kernel path was actually exercised" | tee -a "$RESULT_FILE"
  fi

  rm -f "$dump_ref" "$dump_kernel"
done

echo "" | tee -a "$RESULT_FILE"
if [[ "$ANY_FALLBACK_SEEN" -eq 1 ]]; then
  echo "== RESULT_MARKER exit=0 fallback_seen=1 (logit comparison ran, but see the warnings above -- it may not cover the real kernel path) ==" | tee -a "$RESULT_FILE"
else
  echo "== RESULT_MARKER exit=0 fallback_seen=0 ==" | tee -a "$RESULT_FILE"
fi
exit 0
