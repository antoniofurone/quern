#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_moe_expert_pick_diagnostic_qualification.sh over SSH).
#
# Issue #161: before writing any frequency-aware (GDSF-style) eviction
# policy for `BoundedCache` (#96), find out whether real MoE expert
# selection is actually skewed enough for one to beat plain LRU, or
# close enough to uniform that it wouldn't move the needle -- a
# question #116's own single-prompt benchmark can't answer (one topic,
# greedy decoding, 20 tokens isn't a believable sample of the model's
# real workload; see the conversation that motivated this script).
#
# Runs the real `Qwen3-30B-A3B` checkpoint once per prompt below (each
# a different topic/domain, so expert selection isn't just reflecting
# one narrow subject), with QUERN_LOG_EXPERT_PICKS=1 so
# `qwen3.rs::log_expert_pick_diagnostic` dumps cumulative per-(layer,
# expert) selection counts at the end of each run. RUST_LOG=info (not
# debug): this diagnostic doesn't need the per-step `forward_batch
# breakdown` lines #103's own profiling uses, and skipping them keeps
# each log small across 8 separate runs.
set -euo pipefail

BRANCH="${1:?usage: qwen3_moe_expert_pick_diagnostic.sh <branch-or-commit> [hf-repo] [max-tokens-per-prompt]}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
RESULT_FILE="$HOME/quern-expert-pick-result.txt"
MAX_TOKENS="${3:-80}"
# Same reasoning as qwen3_moe_profile_single_token_decode.sh's own
# MAX_RAM_PCT=20: the default 50% budget reproducibly OOM-kills while
# loading this ~57GB checkpoint under RunPod's tighter-than-nominal
# cgroup limits.
MAX_RAM_PCT=20

# Eight different topics/domains, deliberately not variations on one
# subject -- if a MoE router specializes by domain (plausible, not
# confirmed), one topic alone would show whichever experts that
# domain happens to use and look however skewed/uniform that domain
# is, not what skew looks like across a realistic mix of traffic.
PROMPTS=(
  "astronomy:Tell me a short fact about the planet Mars."
  "cooking:Give me a simple recipe for a classic tomato pasta sauce."
  "history:Describe the main causes of the French Revolution."
  "code:Write a Python function that checks if a string is a palindrome."
  "poetry:Write a short poem about the changing of the seasons."
  "sports:Explain the basic rules of how scoring works in tennis."
  "finance:Explain what compound interest means with a simple example."
  "math:Explain how to solve a quadratic equation using the quadratic formula."
)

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

echo "== Downloading $MODEL_REPO (sharded, ~61GB) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

LOG_FILES=()
for entry in "${PROMPTS[@]}"; do
  tag="${entry%%:*}"
  prompt="${entry#*:}"
  log_file="$HOME/quern-expert-pick-$tag.log"
  echo "== Generating ($tag, $MAX_TOKENS tokens): $prompt ==" | tee -a "$RESULT_FILE"
  set +e
  QUERN_LOG_EXPERT_PICKS=1 QUERN_LOG_FORMAT=json RUST_LOG=info "$HOME/quern/target/release/quern" \
    --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --max-ram-pct "$MAX_RAM_PCT" --gpu "$prompt" \
    </dev/null >"$log_file" 2>&1
  RUN_EXIT=$?
  set -e
  if [[ "$RUN_EXIT" -ne 0 ]]; then
    echo "== $tag FAILED exit=$RUN_EXIT -- see $log_file ==" | tee -a "$RESULT_FILE"
    tail -20 "$log_file" | tee -a "$RESULT_FILE"
    continue
  fi
  LOG_FILES+=("$log_file")
  echo "== $tag done ==" | tee -a "$RESULT_FILE"
done

if [[ ${#LOG_FILES[@]} -eq 0 ]]; then
  echo "== RESULT_MARKER exit=1 (every prompt failed, nothing to analyze) ==" | tee -a "$RESULT_FILE"
  exit 1
fi

echo "== Per-prompt and merged expert-selection-skew analysis (issue #161) ==" | tee -a "$RESULT_FILE"
python3 "$HOME/quern/cloud/runpod/remote/analyze_expert_picks.py" "${LOG_FILES[@]}" | tee -a "$RESULT_FILE"

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
exit 0
