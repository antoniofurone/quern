#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_profile_single_token_decode_qualification.sh over SSH).
# Issue #134's performance follow-up: instrument the single-request
# GPU/CPU decode path instead of guessing a fifth time at where the
# remaining ~150-200x gap from llama.cpp's real RTX 4090 number goes
# (see docs/models/gpt-oss.md's "Performance" section for the four
# fixes already applied and the numbers each one produced). Same
# methodology as issue #103's qwen3_moe_profile_single_token_decode.sh.
#
# One or two unbatched `quern` generations (CPU, `--gpu`, or both --
# selected by the 4th argument, default "both") against the real
# gpt-oss-20b checkpoint, with RUST_LOG=debug, parsing the
# `forward_batch breakdown` log line gpt_oss.rs's forward_batch now
# emits (embed/attn/mlp_norm/router/experts/lm_head cache-miss and
# timing breakdown -- one category fewer than qwen3.rs's own: no
# dense-FFN branch, since every gpt-oss layer is MoE, and mlp_norm/
# router/experts are split out instead of one combined moe_ms, since
# gpt-oss's fused-tensor MoE dispatch has its own router/expert cost
# split worth seeing separately).
set -euo pipefail

BRANCH="${1:?usage: gpt_oss_profile_single_token_decode.sh <branch-or-commit> [hf-repo] [max-tokens] [cpu|gpu]}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
# 20 by default, same as qwen3's own profiling script -- enough steady-
# state decode steps (after the 3-step cold-cache warm-up the analyzer
# skips) to average over, without an excessively long/costly cloud run.
MAX_TOKENS="${3:-20}"
# "cpu", "gpu", or "both" -- which path(s) to instrument. "both" runs
# the generation twice (separate log files) after a single build+
# download, since the setup cost (cargo build, ~38GB model fetch) is
# identical either way and the user's real deployment target includes
# plain 16GB GPU-less machines, making the CPU number matter just as
# much as the GPU one -- not worth a second full pod lifecycle to get it.
MODE="${4:-both}"
# "0" (default): only the existing widen-based GPU path. "1": only
# issue #134's direct-BF16 GEMM path (QUERN_GPT_OSS_BF16_NATIVE_GEMM,
# see gpu.rs's own doc comment on `matmul_wt_batched_cached_bf16_native`
# for why cuBLAS needs A/B narrowed to BF16 together, not just the
# weight). "both": run the gpu mode twice, once each way, in the same
# pod visit (one build + one ~38GB download serves both, rather than
# two separate pod lifecycles) -- the rows=1 (decode) timing A/B this
# path's own implementation instructions asked for. Ignored for the cpu
# mode: that path never holds a `gpu::Matmul` at all, so the env var is
# a no-op there, and running it twice would just waste time measuring
# the same thing.
BF16_NATIVE="${5:-0}"
RESULT_FILE="$HOME/quern-gpt-oss-profile-result.txt"
PROMPT="Tell me a short fact about the planet Mars."

# The real generated text (`generate.rs`'s own `print!("{chunk}")`,
# streamed token-by-token with no trailing newline per chunk) and the
# RUST_LOG=debug JSON tracing lines share the same stdout/stderr stream
# this script redirects into one log file -- found (2027-01-02, this
# same A/B validation run) that the previous `grep -v '"message":"forward'
# | tail -5` approach never actually filtered anything out for gpt-oss:
# its own message field is `"gpt-oss forward_batch breakdown"`, which
# that pattern doesn't match at all, so "Generated text" sections (and
# this script's own A/B diff) were silently showing/diffing trailing
# debug JSON instead of the model's real output -- the diff then always
# "found a difference" (different per-step counters between runs),
# telling nothing about actual correctness. Each JSON tracing line is
# self-contained on its own line (its own trailing newline from
# tracing-subscriber), so stripping every `{"timestamp":...}\n` match
# leaves only the real printed text, wherever it's interleaved.
extract_generated_text() {
  python3 -I -c '
import re, sys
with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
    data = f.read()
sys.stdout.write(re.sub(r"\{\"timestamp\":.*?\}\n", "", data))
' "$1"
}

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== Profiling: $MODEL_REPO @ branch $BRANCH, mode=$MODE =="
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
  # See gpt_oss_check.sh's own comment: some RunPod base images (seen
  # on an H100 pod) already ship a conflicting NVIDIA CUDA apt source
  # list, which makes `apt-get update` fail outright once this fresh
  # keyring package adds its own -- remove any pre-existing one first.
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
# GNU time (not bash's own builtin `time`, which can't report RSS) --
# issue #134's expert-row-cache follow-up: peak RAM is the one figure
# this script couldn't report before, needed to confirm the new cache's
# explicit budget partition (GptOssModel::load's own moe_cache_budget)
# doesn't push real usage over --max-ram-pct's limit.
command -v /usr/bin/time >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq time; }

echo "== Cloning quern @ $BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern"
(cd "$HOME/quern" && git rev-parse HEAD) | tee -a "$RESULT_FILE"

echo "== cargo build --release --features gpu (one binary serves both the CPU and --gpu modes) ==" | tee -a "$RESULT_FILE"
set +e
(cd "$HOME/quern" && cargo build --release --features gpu) 2>&1 | tail -20 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi

echo "== Downloading $MODEL_REPO (sharded, ~38GB) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

MODES_TO_RUN=()
case "$MODE" in
  both) MODES_TO_RUN=(cpu gpu) ;;
  cpu|gpu) MODES_TO_RUN=("$MODE") ;;
  *) echo "== RESULT_MARKER exit=2 (unknown mode '$MODE', expected cpu/gpu/both) ==" | tee -a "$RESULT_FILE"; exit 2 ;;
esac
GPU_VARIANTS=()
case "$BF16_NATIVE" in
  0|1) GPU_VARIANTS=("$BF16_NATIVE") ;;
  both) GPU_VARIANTS=("0" "1") ;;
  *) echo "== RESULT_MARKER exit=2 (unknown bf16-native '$BF16_NATIVE', expected 0/1/both) ==" | tee -a "$RESULT_FILE"; exit 2 ;;
esac

OVERALL_EXIT=0
for RUN_MODE in "${MODES_TO_RUN[@]}"; do
  GPU_FLAG=""
  VARIANTS=("0")
  if [[ "$RUN_MODE" == "gpu" ]]; then
    GPU_FLAG="--gpu"
    VARIANTS=("${GPU_VARIANTS[@]}")
  fi
  for VARIANT in "${VARIANTS[@]}"; do
    SUFFIX="$RUN_MODE"
    NATIVE_ENV=""
    if [[ "$RUN_MODE" == "gpu" && "$VARIANT" == "1" ]]; then
      SUFFIX="gpu-bf16native"
      NATIVE_ENV="QUERN_GPT_OSS_BF16_NATIVE_GEMM=1"
    fi
    LOG_FILE="$HOME/quern-gpt-oss-profile-run-$SUFFIX.log"
    TIME_FILE="$HOME/quern-gpt-oss-profile-time-$SUFFIX.log"

    echo "== Generation ($MAX_TOKENS tokens, mode=$SUFFIX, RUST_LOG=debug) ==" | tee -a "$RESULT_FILE"
    set +e
    # QUERN_GPT_OSS_MOE_KEY_DIAG (issue #134's own MoeKeyDiag): harmless
    # on the CPU-only path (expert_mlp's early-return branch there never
    # reaches the diagnostic code at all), and only an extra GPU-cache
    # lock peek per expert lookup on the --gpu path -- acceptable for a
    # single diagnostic run like this one, not left on by default.
    # `/usr/bin/time -v -o "$TIME_FILE"` writes *its own* report to a
    # separate file (not stderr), so it never mixes into the
    # RUST_LOG=debug JSON lines the analyzer below parses out of
    # LOG_FILE. $NATIVE_ENV is empty (no-op) unless this is the
    # direct-BF16-GEMM variant.
    /usr/bin/time -v -o "$TIME_FILE" -- env QUERN_LOG_FORMAT=json RUST_LOG=debug QUERN_GPT_OSS_MOE_KEY_DIAG=1 $NATIVE_ENV "$HOME/quern/target/release/quern" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" $GPU_FLAG "$PROMPT" \
      </dev/null >"$LOG_FILE" 2>&1
    RUN_EXIT=$?
    set -e
    if [[ "$RUN_EXIT" -ne 0 ]]; then
      echo "== mode=$SUFFIX RESULT_MARKER exit=$RUN_EXIT (generation failed -- see $LOG_FILE) ==" | tee -a "$RESULT_FILE"
      tail -40 "$LOG_FILE" | tee -a "$RESULT_FILE"
      OVERALL_EXIT="$RUN_EXIT"
      continue
    fi
    echo "== Generated text (mode=$SUFFIX) ==" | tee -a "$RESULT_FILE"
    extract_generated_text "$LOG_FILE" | tee -a "$RESULT_FILE"
    echo "== Peak RSS, mode=$SUFFIX (issue #134's expert-row-cache RAM-pressure check) ==" | tee -a "$RESULT_FILE"
    grep "Maximum resident set size" "$TIME_FILE" | tee -a "$RESULT_FILE"

    echo "== Per-decode-step breakdown, mode=$SUFFIX (prefill excluded) ==" | tee -a "$RESULT_FILE"
    python3 "$HOME/quern/cloud/runpod/remote/analyze_gpt_oss_breakdown.py" "$LOG_FILE" | tee -a "$RESULT_FILE"
  done
done

if [[ " ${GPU_VARIANTS[*]} " == *" 0 "* && " ${GPU_VARIANTS[*]} " == *" 1 "* ]] && [[ " ${MODES_TO_RUN[*]} " == *" gpu "* ]]; then
  echo "== Generated-text A/B diff, widen-based vs direct-BF16-GEMM (temp=0 greedy decode -- any divergence here is the correctness check this path's own implementation instructions asked for) ==" | tee -a "$RESULT_FILE"
  diff <(extract_generated_text "$HOME/quern-gpt-oss-profile-run-gpu.log") \
       <(extract_generated_text "$HOME/quern-gpt-oss-profile-run-gpu-bf16native.log") \
    | tee -a "$RESULT_FILE" || echo "(diff exit!=0 means a difference was found -- see above; exit=0 means the generated text matched exactly)" | tee -a "$RESULT_FILE"
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
