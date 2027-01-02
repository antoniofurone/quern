#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_bf16_validate_round2_qualification.sh over SSH).
#
# Issue #134, round 2 of validating the direct-BF16 GEMM path
# (QUERN_GPT_OSS_BF16_NATIVE_GEMM), agreed before enabling it by
# default anywhere: round 1's own A/B check only diffed the *text* of
# one prompt's generation, which a single-prompt run can't rule out
# hiding an argmax flip a different prompt's own expert routing would
# expose, and says nothing about the *magnitude* of any real but
# non-flipping numeric drift. Also found, while reviewing round 1's
# own result, that running the two paths back-to-back on the same pod
# (old, then new) lets the second one benefit from an OS page-cache
# already warmed by the first touching every model weight file at
# least once -- a real bias in that comparison's own timing, not in
# its correctness check.
#
# This script, in one pod session (one build, one ~38GB download):
#   A. Logit-level correctness: several distinct prompts, each run on
#      both paths, comparing the *actual* logits (not just sampled
#      text) at every generated position -- covers the prefill-derived
#      first token and every KV-cache decode step after it.
#   B. Timing A/B, alternating execution order (old, new, new, old),
#      on a longer generation than round 1's 30 tokens, so the
#      averages below aren't dominated by early cold-miss steps.
#   C. One nsys CUDA+NVTX trace per path, over that same longer
#      generation, to see conversions/allocations/compute/syncs with
#      the cache mostly warm.
set -euo pipefail

BRANCH="${1:?usage: gpt_oss_bf16_validate_round2.sh <branch-or-commit> [hf-repo]}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
RESULT_FILE="$HOME/quern-gpt-oss-bf16-validate2-result.txt"

# Four distinct prompts -- different topics so the MoE router's own
# expert selection differs across them (nothing about which prompt's
# tokens route to which expert is controlled here), not just different
# wording of the same fact, which is the whole point of not trusting a
# single prompt's own correctness check.
PROMPTS=(
  "Tell me a short fact about the planet Mars."
  "What is the capital of Japan?"
  "Explain photosynthesis in one sentence."
  "Write a haiku about the ocean."
)
MAX_TOKENS_CORRECTNESS=12
# 80, not round 1's 30 -- point 2's own request: separate cold-miss
# steps from no-miss steps, which needs enough decode steps past the
# point every distinct (layer, expert) pair this run ever touches has
# already been uploaded once.
MAX_TOKENS_TIMING=80
MAX_TOKENS_NSYS=60
TIMING_PROMPT="Tell me a short fact about the planet Mars."

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== gpt-oss BF16-native validation round 2: $MODEL_REPO @ branch $BRANCH =="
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
  sudo rm -f /etc/apt/sources.list.d/cuda*.list
  sudo dpkg -i "/tmp/$KEYRING_DEB"
  sudo apt-get update -qq
  sudo apt-get install -y -qq cuda-libraries-12-0 2>&1 | tail -20
fi

echo "== Checking for libnvToolsExt (NVTX) ==" | tee -a "$RESULT_FILE"
if ldconfig -p | grep -q libnvToolsExt.so; then
  echo "libnvToolsExt.so already present -- skipping install" | tee -a "$RESULT_FILE"
else
  sudo apt-get install -y -qq cuda-nvtx-12-0 2>&1 | tail -20
fi

echo "== Installing Nsight Systems CLI ==" | tee -a "$RESULT_FILE"
if command -v nsys >/dev/null 2>&1; then
  echo "nsys already present: $(nsys --version 2>&1 | head -1)" | tee -a "$RESULT_FILE"
else
  sudo apt-get update -qq || true
  PKG="$(apt-cache pkgnames 2>/dev/null | grep -E '^nsight-systems-[0-9]' | sort -V | tail -1)"
  if [[ -n "$PKG" ]]; then
    echo "Installing $PKG" | tee -a "$RESULT_FILE"
    sudo apt-get install -y -qq "$PKG" 2>&1 | tail -30
  else
    echo "No versioned nsight-systems-<digit>* package found -- trying cuda-nsight-systems-12-0" | tee -a "$RESULT_FILE"
    sudo apt-get install -y -qq cuda-nsight-systems-12-0 2>&1 | tail -30
  fi
fi
NSYS_BIN="$(command -v nsys || true)"
if [[ -z "$NSYS_BIN" ]]; then
  NSYS_BIN="$(find /opt/nvidia -maxdepth 4 -name nsys -type f 2>/dev/null | head -1)"
fi
if [[ -z "$NSYS_BIN" ]]; then
  echo "== RESULT_MARKER exit=1 (nsys not found after install attempt) ==" | tee -a "$RESULT_FILE"
  exit 1
fi
echo "Using nsys at: $NSYS_BIN" | tee -a "$RESULT_FILE"
"$NSYS_BIN" --version 2>&1 | tee -a "$RESULT_FILE"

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

echo "== Downloading $MODEL_REPO (sharded, ~38GB) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

QUERN_BIN="$HOME/quern/target/release/quern"

# ---------------------------------------------------------------------
# Part A: logit-level correctness across several prompts.
# ---------------------------------------------------------------------
echo "" | tee -a "$RESULT_FILE"
echo "== Part A: logit-level correctness (QUERN_DUMP_LOGITS, $MAX_TOKENS_CORRECTNESS tokens/prompt) ==" | tee -a "$RESULT_FILE"
for idx in "${!PROMPTS[@]}"; do
  prompt="${PROMPTS[$idx]}"
  dump_old="$HOME/quern-logits-old-$idx.bin"
  dump_new="$HOME/quern-logits-new-$idx.bin"
  echo "-- prompt $idx: $prompt --" | tee -a "$RESULT_FILE"

  env QUERN_LOG_FORMAT=json QUERN_DUMP_LOGITS="$dump_old" \
    "$QUERN_BIN" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS_CORRECTNESS" --gpu "$prompt" \
    </dev/null >"$HOME/quern-correctness-old-$idx.log" 2>&1
  env QUERN_LOG_FORMAT=json QUERN_DUMP_LOGITS="$dump_new" QUERN_GPT_OSS_BF16_NATIVE_GEMM=1 \
    "$QUERN_BIN" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS_CORRECTNESS" --gpu "$prompt" \
    </dev/null >"$HOME/quern-correctness-new-$idx.log" 2>&1

  python3 "$HOME/quern/cloud/runpod/remote/analyze_gpt_oss_logit_diff.py" "$dump_old" "$dump_new" "prompt $idx" | tee -a "$RESULT_FILE"
  rm -f "$dump_old" "$dump_new"
done

# ---------------------------------------------------------------------
# Part B: timing A/B, alternating order (old, new, new, old), longer
# generation.
# ---------------------------------------------------------------------
echo "" | tee -a "$RESULT_FILE"
echo "== Part B: timing A/B, alternating order, $MAX_TOKENS_TIMING tokens =="  | tee -a "$RESULT_FILE"
RUN_ORDER=(old new new old)
for rep in "${!RUN_ORDER[@]}"; do
  variant="${RUN_ORDER[$rep]}"
  log_file="$HOME/quern-timing-$variant-$rep.log"
  native_env=""
  [[ "$variant" == "new" ]] && native_env="QUERN_GPT_OSS_BF16_NATIVE_GEMM=1"
  echo "-- rep $rep: variant=$variant --" | tee -a "$RESULT_FILE"
  env QUERN_LOG_FORMAT=json RUST_LOG=debug QUERN_GPT_OSS_MOE_KEY_DIAG=1 $native_env \
    "$QUERN_BIN" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS_TIMING" --gpu "$TIMING_PROMPT" \
    </dev/null >"$log_file" 2>&1
  grep '"message":"generation complete"' "$log_file" | tee -a "$RESULT_FILE"
  python3 "$HOME/quern/cloud/runpod/remote/analyze_gpt_oss_breakdown.py" "$log_file" | tee -a "$RESULT_FILE"
done

# ---------------------------------------------------------------------
# Part C: one nsys CUDA+NVTX trace per path.
# ---------------------------------------------------------------------
echo "" | tee -a "$RESULT_FILE"
echo "== Part C: nsys CUDA+NVTX trace per path, $MAX_TOKENS_NSYS tokens ==" | tee -a "$RESULT_FILE"
for variant in old new; do
  native_env=""
  [[ "$variant" == "new" ]] && native_env="QUERN_GPT_OSS_BF16_NATIVE_GEMM=1"
  nsys_rep="$HOME/quern-gpt-oss-nsys2-$variant.nsys-rep"
  run_log="$HOME/quern-gpt-oss-nsys2-$variant-run.log"
  echo "-- variant=$variant --" | tee -a "$RESULT_FILE"
  env RUST_LOG=debug QUERN_LOG_FORMAT=json QUERN_NVTX=1 $native_env "$NSYS_BIN" profile \
    --trace=cuda,nvtx \
    --force-overwrite=true \
    --output="$nsys_rep" \
    -- "$QUERN_BIN" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS_NSYS" --gpu "$TIMING_PROMPT" \
    </dev/null >"$run_log" 2>&1

  echo "-- [$variant] nsys stats: CUDA API summary --" | tee -a "$RESULT_FILE"
  "$NSYS_BIN" stats --report cuda_api_sum --format table --force-export=true "$nsys_rep" 2>&1 | tee -a "$RESULT_FILE"
  echo "-- [$variant] nsys stats: GPU kernel summary --" | tee -a "$RESULT_FILE"
  "$NSYS_BIN" stats --report cuda_gpu_kern_sum --format table --force-export=true "$nsys_rep" 2>&1 | tee -a "$RESULT_FILE"
  echo "-- [$variant] nsys stats: GPU memory-copy time summary --" | tee -a "$RESULT_FILE"
  "$NSYS_BIN" stats --report cuda_gpu_mem_time_sum --format table --force-export=true "$nsys_rep" 2>&1 | tee -a "$RESULT_FILE"
  echo "-- [$variant] nsys stats: NVTX range summary --" | tee -a "$RESULT_FILE"
  "$NSYS_BIN" stats --report nvtx_sum --format table --force-export=true "$nsys_rep" 2>&1 | tee -a "$RESULT_FILE"
done

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
exit 0
