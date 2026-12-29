#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_cache_ab_test.sh over SSH).
#
# Issue #134's expert-row-cache follow-up: a cross-pod comparison of
# tok/s before vs. after that cache (two separate pod lifecycles) can't
# be trusted -- pod-to-pod variance swamps the signal (a real review
# point). This does a same-pod A/B instead: one pod, one model download,
# two separate git clones/builds (the commit right before the cache was
# added, and the current HEAD with it), run back-to-back with identical
# prompt/seed/temp/thread-count/--max-ram-pct, CPU-only (the cache only
# touches that path -- --gpu is already confirmed unaffected, 0/0 on its
# own cache-stats fields every time). Run order is BEFORE,AFTER then
# AFTER,BEFORE (reversed) so neither commit is unfairly favored by
# running second with an already-page-cache-warm model file on disk.
set -euo pipefail

BEFORE_REF="${1:?usage: gpt_oss_cache_ab_test.sh <before-ref> <after-ref> [hf-repo] [max-tokens]}"
AFTER_REF="${2:?usage: gpt_oss_cache_ab_test.sh <before-ref> <after-ref> [hf-repo] [max-tokens]}"
MODEL_REPO="${3:-unsloth/gpt-oss-20b-BF16}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
MAX_TOKENS="${4:-20}"
PROMPT="Tell me a short fact about the planet Mars."
RESULT_FILE="$HOME/quern-gpt-oss-ab-result.txt"
# Pinned identically across every run below -- not the pod's own
# thread/RAM defaults, so a difference in either can never explain a
# difference in the numbers.
THREADS=4
MAX_RAM_PCT=50

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== A/B: before=$BEFORE_REF after=$AFTER_REF, model=$MODEL_REPO, threads=$THREADS, max-ram-pct=$MAX_RAM_PCT =="
  echo "== free -h =="
  free -h
  echo "== df -h (disk) =="
  df -h /
} | tee "$RESULT_FILE"

command -v python3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3; }
command -v /usr/bin/time >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq time; }

echo "== Installing Rust (rustup, stable) ==" | tee -a "$RESULT_FILE"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
source "$HOME/.cargo/env"
rustc --version | tee -a "$RESULT_FILE"

echo "== Cloning $AFTER_REF once, just to fetch the model + get this A/B's own analyzer script ==" | tee -a "$RESULT_FILE"
# `--branch` only resolves a branch/tag name, not an arbitrary commit
# SHA -- same reasoning as `$BEFORE_REF`'s identical fallback just
# below (a bug fixed here to match it: this clone used to lack it,
# and failed outright whenever `$AFTER_REF` was a raw SHA rather than
# a branch name).
git clone --quiet --branch "$AFTER_REF" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern-after" 2>/dev/null || \
  (git clone --quiet https://github.com/antoniofurone/quern.git "$HOME/quern-after" && cd "$HOME/quern-after" && git checkout --quiet "$AFTER_REF")
(cd "$HOME/quern-after" && git rev-parse HEAD) | tee -a "$RESULT_FILE"

echo "== Downloading $MODEL_REPO once (sharded, ~38GB; shared by every build below) ==" | tee -a "$RESULT_FILE"
python3 "$HOME/quern-after/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"

echo "== cargo build --release (after=$AFTER_REF, already cloned) ==" | tee -a "$RESULT_FILE"
(cd "$HOME/quern-after" && cargo build --release) 2>&1 | tail -20 | tee -a "$RESULT_FILE"

echo "== Cloning $BEFORE_REF ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BEFORE_REF" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern-before" 2>/dev/null || \
  (git clone --quiet https://github.com/antoniofurone/quern.git "$HOME/quern-before" && cd "$HOME/quern-before" && git checkout --quiet "$BEFORE_REF")
(cd "$HOME/quern-before" && git rev-parse HEAD) | tee -a "$RESULT_FILE"

echo "== cargo build --release (before=$BEFORE_REF) ==" | tee -a "$RESULT_FILE"
(cd "$HOME/quern-before" && cargo build --release) 2>&1 | tail -20 | tee -a "$RESULT_FILE"

run_one() {
  local label="$1" binary="$2"
  local log_file="$HOME/quern-gpt-oss-ab-$label.log"
  local time_file="$HOME/quern-gpt-oss-ab-time-$label.log"
  echo "== Run $label ($MAX_TOKENS tokens, CPU-only, RUST_LOG=debug) ==" | tee -a "$RESULT_FILE"
  /usr/bin/time -v -o "$time_file" -- env QUERN_LOG_FORMAT=json RUST_LOG=debug QUERN_GPT_OSS_MOE_KEY_DIAG=1 RAYON_NUM_THREADS="$THREADS" \
    "$binary" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --threads "$THREADS" --max-ram-pct "$MAX_RAM_PCT" "$PROMPT" \
    </dev/null >"$log_file" 2>&1
  echo "== Generated text ($label) ==" | tee -a "$RESULT_FILE"
  grep -v '"message":"forward' "$log_file" | tail -5 | tee -a "$RESULT_FILE"
  echo "== Peak RSS ($label) ==" | tee -a "$RESULT_FILE"
  grep "Maximum resident set size" "$time_file" | tee -a "$RESULT_FILE"
  echo "== Per-decode-step breakdown ($label) ==" | tee -a "$RESULT_FILE"
  python3 "$HOME/quern-after/cloud/runpod/remote/analyze_gpt_oss_breakdown.py" "$log_file" | tee -a "$RESULT_FILE"
}

# Pass 1: before, then after.
run_one "before_1" "$HOME/quern-before/target/release/quern"
run_one "after_1" "$HOME/quern-after/target/release/quern"
# Pass 2: reversed order -- controls for either commit being favored by
# running second against an already-page-cache-warm model file.
run_one "after_2" "$HOME/quern-after/target/release/quern"
run_one "before_2" "$HOME/quern-before/target/release/quern"

echo "== Output-identity check (greedy decode, temp=0 -- every run's generated text must match byte-for-byte) ==" | tee -a "$RESULT_FILE"
# The CLI streams generated text via plain print!/println! to stdout
# (no newline between chunks -- only tracing's own JSON lines end in
# one), interleaved in this same log with RUST_LOG=debug's own JSON
# lines. A line-by-line strip of everything from the first
# `{"timestamp":` onward still left a real mismatch risk: whether a
# given run has one JSON-only line more or fewer than another (e.g.
# one extra tracing::info! at load time) changes that *file's own line
# count*, not the text the CLI printed -- a prior run of this script
# flagged MISMATCH purely from that, not from any real output
# difference (confirmed by hand). Deleting newlines entirely instead
# of just stripping per-line reconstructs the exact character stream
# the CLI printed, with no sensitivity left to how many JSON-only
# lines happened to sit in between.
for label in before_1 after_1 after_2 before_2; do
  sed -E 's/\{"timestamp":.*$//' "$HOME/quern-gpt-oss-ab-$label.log" 2>/dev/null | tr -d '\n' > "/tmp/ab-tokens-$label.txt" || true
done
if diff -q /tmp/ab-tokens-before_1.txt /tmp/ab-tokens-after_1.txt >/dev/null 2>&1 && \
   diff -q /tmp/ab-tokens-before_1.txt /tmp/ab-tokens-after_2.txt >/dev/null 2>&1 && \
   diff -q /tmp/ab-tokens-before_1.txt /tmp/ab-tokens-before_2.txt >/dev/null 2>&1; then
  echo "MATCH: all four runs produced identical generated text" | tee -a "$RESULT_FILE"
else
  echo "MISMATCH: at least one run's generated text differs -- see /tmp/ab-tokens-*.txt on the pod" | tee -a "$RESULT_FILE"
fi

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
