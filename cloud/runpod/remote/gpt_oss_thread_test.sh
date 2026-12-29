#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_thread_test.sh over SSH).
#
# Issue #134 follow-up to the direct-BF16-kernel win: CPU decode's
# per-token expert time is now almost entirely matmul (the conversion
# cost the kernel removed), parallelized across --threads via rayon --
# so more threads might help further. One build, one model download,
# six runs at --threads 4/8/16, each repeated in alternating order
# (4,8,16,16,8,4) to control for page-cache/thermal warm-up bias, same
# prompt/seed/temp/--max-ram-pct across every run. CPU-only (no --gpu).
set -euo pipefail

REF="${1:?usage: gpt_oss_thread_test.sh <ref> [hf-repo] [max-tokens]}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
MAX_TOKENS="${3:-20}"
PROMPT="Tell me a short fact about the planet Mars."
RESULT_FILE="$HOME/quern-gpt-oss-thread-result.txt"
MAX_RAM_PCT=50

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== Thread test: ref=$REF, model=$MODEL_REPO, max-ram-pct=$MAX_RAM_PCT =="
  echo "== free -h =="
  free -h
  echo "== nproc =="
  nproc
} | tee "$RESULT_FILE"

command -v python3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3; }
command -v /usr/bin/time >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq time; }

echo "== Installing Rust (rustup, stable) ==" | tee -a "$RESULT_FILE"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
source "$HOME/.cargo/env"
rustc --version | tee -a "$RESULT_FILE"

echo "== Cloning $REF ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$REF" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern" 2>/dev/null || \
  (git clone --quiet https://github.com/antoniofurone/quern.git "$HOME/quern" && cd "$HOME/quern" && git checkout --quiet "$REF")
(cd "$HOME/quern" && git rev-parse HEAD) | tee -a "$RESULT_FILE"

echo "== Downloading $MODEL_REPO (~38GB) ==" | tee -a "$RESULT_FILE"
python3 "$HOME/quern/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"

echo "== cargo build --release ==" | tee -a "$RESULT_FILE"
(cd "$HOME/quern" && cargo build --release) 2>&1 | tail -20 | tee -a "$RESULT_FILE"

BINARY="$HOME/quern/target/release/quern"

run_one() {
  local label="$1" threads="$2"
  local log_file="$HOME/quern-gpt-oss-thread-$label.log"
  local time_file="$HOME/quern-gpt-oss-thread-time-$label.log"
  echo "== Run $label (threads=$threads, $MAX_TOKENS tokens, CPU-only) ==" | tee -a "$RESULT_FILE"
  /usr/bin/time -v -o "$time_file" -- env QUERN_LOG_FORMAT=json RUST_LOG=debug RAYON_NUM_THREADS="$threads" \
    "$BINARY" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --threads "$threads" --max-ram-pct "$MAX_RAM_PCT" "$PROMPT" \
    </dev/null >"$log_file" 2>&1
  echo "== Generated text ($label) ==" | tee -a "$RESULT_FILE"
  grep -v '"message":"forward' "$log_file" | tail -5 | tee -a "$RESULT_FILE"
  echo "== Peak RSS ($label) ==" | tee -a "$RESULT_FILE"
  grep "Maximum resident set size" "$time_file" | tee -a "$RESULT_FILE"
  echo "== decode/prefill tok/s ($label) ==" | tee -a "$RESULT_FILE"
  grep -o '"decode_tokens_per_sec":[0-9.]*\|"prefill_tokens_per_sec":[0-9.]*' "$log_file" | tee -a "$RESULT_FILE"
}

# Alternating order (4,8,16,16,8,4) so no single thread-count is
# unfairly favored or penalized by always running first/last against a
# cold/warm page cache.
run_one "t4_1" 4
run_one "t8_1" 8
run_one "t16_1" 16
run_one "t16_2" 16
run_one "t8_2" 8
run_one "t4_2" 4

echo "== Output-identity check (greedy decode, temp=0 -- thread count must never change the result) ==" | tee -a "$RESULT_FILE"
for label in t4_1 t8_1 t16_1 t16_2 t8_2 t4_2; do
  sed -E 's/\{"timestamp":.*$//' "$HOME/quern-gpt-oss-thread-$label.log" 2>/dev/null | tr -d '\n' > "/tmp/thread-tokens-$label.txt" || true
done
if diff -q /tmp/thread-tokens-t4_1.txt /tmp/thread-tokens-t8_1.txt >/dev/null 2>&1 && \
   diff -q /tmp/thread-tokens-t4_1.txt /tmp/thread-tokens-t16_1.txt >/dev/null 2>&1 && \
   diff -q /tmp/thread-tokens-t4_1.txt /tmp/thread-tokens-t16_2.txt >/dev/null 2>&1 && \
   diff -q /tmp/thread-tokens-t4_1.txt /tmp/thread-tokens-t8_2.txt >/dev/null 2>&1 && \
   diff -q /tmp/thread-tokens-t4_1.txt /tmp/thread-tokens-t4_2.txt >/dev/null 2>&1; then
  echo "MATCH: all six runs produced identical generated text" | tee -a "$RESULT_FILE"
else
  echo "MISMATCH: at least one run's generated text differs -- see /tmp/thread-tokens-*.txt on the pod" | tee -a "$RESULT_FILE"
fi

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
