#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_moe_qualification.sh over SSH, not meant to be run by hand
# unless debugging that script). Answers the question
# docs/benchmarks/qwen3-moe-qualification.md has left open since issue
# #65 landed: does the MoE forward pass (routing + per-expert SwiGLU)
# actually run against *real* `Qwen3-30B-A3B` weight data -- not just
# resolve the right tensor *names* (already confirmed exhaustively
# without downloading any weights, see that file's own history) but
# load real bf16 data and produce a real, sane completion. CPU-only on
# purpose: this isolates "does MoE-at-this-scale work at all" from
# issue #77's separate, already-answered --gpu throughput question --
# a GPU pod is used here only because that's what's available/cheap on
# this provider, not because --gpu is being exercised.
set -euo pipefail

BRANCH="${1:?usage: qwen3_moe_check.sh <git-branch-or-commit>}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
RESULT_FILE="$HOME/quern-qwen3-moe-check-result.txt"
PROMPT="The capital of France is"

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== Testing: $MODEL_REPO @ branch $BRANCH =="
  echo "== free -h (system RAM) =="
  free -h
  echo "== df -h (disk) =="
  df -h /
} | tee "$RESULT_FILE"

echo "== Installing Rust (rustup, stable) ==" | tee -a "$RESULT_FILE"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
source "$HOME/.cargo/env"
rustc --version | tee -a "$RESULT_FILE"

command -v python3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3; }

echo "== Cloning quern @ $BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern"
cd "$HOME/quern"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== cargo build --release (CPU only -- isolating the MoE-at-scale question from issue #77's --gpu one) ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release 2>&1 | tail -20 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi

echo "== Downloading $MODEL_REPO (sharded, ~61GB for the 30B-A3B -- see model.safetensors.index.json's own total_size) ==" | tee -a "$RESULT_FILE"
set +e
DL_START=$(date +%s)
python3 scripts/fetch_hf_model.py --repo "$MODEL_REPO" --out "models/$MODEL_DIR_NAME" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
DL_ELAPSED=$(( $(date +%s) - DL_START ))
set -e
echo "download took ${DL_ELAPSED}s" | tee -a "$RESULT_FILE"
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== du -sh (actual on-disk size after download) ==" | tee -a "$RESULT_FILE"
du -sh "models/$MODEL_DIR_NAME" | tee -a "$RESULT_FILE"

echo "== free -h (after download, before load -- disk cache may already hold some of it) ==" | tee -a "$RESULT_FILE"
free -h | tee -a "$RESULT_FILE"

echo "== Single short generation: does it load and run against real weight data at all? ==" | tee -a "$RESULT_FILE"
echo "(--max 16, capped at 20 real minutes via 'timeout' as a safety net, not an expectation)" | tee -a "$RESULT_FILE"
set +e
timeout 1200 env QUERN_LOG_FORMAT=json ./target/release/quern --model-dir "models/$MODEL_DIR_NAME" \
  --seed 42 --temp 0 --max 16 "$PROMPT" >/tmp/moe_gen.out 2>/tmp/moe_gen.log
GEN_EXIT=$?
set -e
echo "exit=$GEN_EXIT" | tee -a "$RESULT_FILE"
echo "-- stdout (the actual completion) --" | tee -a "$RESULT_FILE"
cat /tmp/moe_gen.out | tee -a "$RESULT_FILE"
echo "-- generation complete log line --" | tee -a "$RESULT_FILE"
grep '"generation complete"' /tmp/moe_gen.log | tail -1 | tee -a "$RESULT_FILE" || echo "(no 'generation complete' line -- see full stderr below)" | tee -a "$RESULT_FILE"
if [[ "$GEN_EXIT" -ne 0 ]]; then
  echo "-- full stderr (generation failed) --" | tee -a "$RESULT_FILE"
  tail -100 /tmp/moe_gen.log | tee -a "$RESULT_FILE"
fi

echo "== RESULT_MARKER exit=$GEN_EXIT ==" | tee -a "$RESULT_FILE"
exit "$GEN_EXIT"
