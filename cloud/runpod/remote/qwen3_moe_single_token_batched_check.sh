#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_moe_single_token_batched_qualification.sh over SSH). Issue
# #101's own real-hardware verification, in two parts:
#
# 1. Correctness: `cargo test --release --features gpu -- --ignored
#    moe_single_token_batched_gpu_matches_cpu` on the AFTER build, against
#    the small `Qwen3-0.6B` checkpoint (same synthetic-MoE-from-real-dense-
#    tensors construction the test itself uses -- see its own doc comment
#    in qwen3.rs) -- confirms the raw `cublasSgemmBatched` FFI call this
#    issue adds produces the same numbers as the sequential per-expert
#    path it replaces, something this project's own GPU-less dev machine
#    can only compile-check, never run.
# 2. Throughput: a single unbatched `quern --gpu` generation against the
#    real `Qwen3-30B-A3B` checkpoint, BEFORE (pre-#101) vs AFTER
#    (post-#101) -- every decode step after the first (prefill) one has
#    `total_tn == 1`, exactly the case #101 targets and #99 (grouping
#    across a *batch*) does not help with at all. Compares
#    `forward_step`'s own `step_ms` field (`path="direct"`, RUST_LOG=debug)
#    across every decode step, not wall-clock, so process-startup/model-
#    load time doesn't dilute the comparison.
set -euo pipefail

BEFORE_REF="${1:?usage: qwen3_moe_single_token_batched_check.sh <before-ref> <after-ref> [hf-repo]}"
AFTER_REF="${2:?usage: qwen3_moe_single_token_batched_check.sh <before-ref> <after-ref> [hf-repo]}"
MODEL_REPO="${3:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
SMALL_MODEL_DIR="$HOME/quern-after/models/Qwen3-0.6B"
RESULT_FILE="$HOME/quern-moe-single-token-batched-result.txt"
MAX_TOKENS=20
PROMPT="Tell me a short fact about the planet Mars."
# The default budget (50% of the cgroup's available RAM) reproducibly
# OOM-kills (exit 137) while loading this ~57GB checkpoint on a RunPod
# pod whose cgroup memory limit -- observed varying 82-100GB across
# otherwise-identical runs -- is far tighter than its nominal instance
# RAM; a 20% budget loads reliably on the same pods (confirmed during
# issue #101's own verification). Applied identically to both builds,
# so it doesn't bias the BEFORE/AFTER comparison.
MAX_RAM_PCT=20

# The real generated text and the RUST_LOG=debug JSON tracing lines
# share one stdout/stderr stream this script redirects into a log
# file. The old `grep -v '"message":"forward pass'` filter matches
# generate.rs's own "forward pass batch"/"forward pass step" lines but
# not qwen3.rs's own "forward_batch breakdown" line, emitted on every
# forward_batch call -- so "Generated text" sections here were showing
# trailing debug JSON instead of the model's real streamed output (same
# bug class gpt-oss hit and fixed, issue #134 commit 6ed6c46, just
# narrower here: "forward pass" doesn't match "forward_batch"). Each
# JSON tracing line is self-contained with its own trailing newline, so
# stripping every `{"timestamp":...}\n` match leaves only the real
# text, regardless of its message field.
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

build_ref() {
  # $1: git ref, $2: destination dir name under $HOME
  echo "== Cloning quern @ $1 into $2 ==" | tee -a "$RESULT_FILE"
  git clone --quiet --branch "$1" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/$2"
  (cd "$HOME/$2" && git rev-parse HEAD) | tee -a "$RESULT_FILE"
  echo "== cargo build --release --features gpu ($2) ==" | tee -a "$RESULT_FILE"
  set +e
  (cd "$HOME/$2" && cargo build --release --features gpu) 2>&1 | tail -20 | tee -a "$RESULT_FILE"
  local build_exit=${PIPESTATUS[0]}
  set -e
  if [[ "$build_exit" -ne 0 ]]; then
    echo "== RESULT_MARKER exit=$build_exit (build of $1 failed) ==" | tee -a "$RESULT_FILE"
    exit "$build_exit"
  fi
}

build_ref "$BEFORE_REF" "quern-before"
build_ref "$AFTER_REF" "quern-after"

echo "== Downloading Qwen/Qwen3-0.6B (small, for the correctness test) ==" | tee -a "$RESULT_FILE"
python3 "$HOME/quern-after/scripts/fetch_hf_model.py" --repo Qwen/Qwen3-0.6B --out "$SMALL_MODEL_DIR" 2>&1 | tail -20 | tee -a "$RESULT_FILE"

echo "== Part 1: GPU-vs-CPU correctness (moe_single_token_batched_gpu_matches_cpu, AFTER build) ==" | tee -a "$RESULT_FILE"
set +e
CORRECTNESS_OUT="$(cd "$HOME/quern-after" && cargo test --release --features gpu -- --ignored moe_single_token_batched_gpu_matches_cpu --test-threads=1 --nocapture 2>&1)"
CORRECTNESS_EXIT=$?
set -e
echo "$CORRECTNESS_OUT" | tee -a "$RESULT_FILE"
if [[ "$CORRECTNESS_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$CORRECTNESS_EXIT (correctness test failed -- see above) ==" | tee -a "$RESULT_FILE"
  exit "$CORRECTNESS_EXIT"
fi
if grep -q "skipping:" <<<"$CORRECTNESS_OUT"; then
  echo "== RESULT_MARKER exit=1 (test skipped -- expected it to actually run and assert on this pod, not skip for any reason, see the skip message above) ==" | tee -a "$RESULT_FILE"
  exit 1
fi
if ! grep -q "test result: ok. 1 passed" <<<"$CORRECTNESS_OUT"; then
  echo "== RESULT_MARKER exit=1 (expected exactly 1 passed test, see output above) ==" | tee -a "$RESULT_FILE"
  exit 1
fi

echo "== Downloading $MODEL_REPO once, shared by both builds (sharded, ~61GB) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern-after/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== free -h (after download, before any load) ==" | tee -a "$RESULT_FILE"
free -h | tee -a "$RESULT_FILE"

run_generation() {
  # $1: label, $2: binary path, $3: log file
  local label="$1" binary="$2" log_file="$3"
  echo "== Part 2: $label generation ($MAX_TOKENS tokens) ==" | tee -a "$RESULT_FILE"
  set +e
  QUERN_LOG_FORMAT=json RUST_LOG=debug "$binary" --model-dir "$MODEL_DIR" --seed 42 --temp 0 --max "$MAX_TOKENS" --max-ram-pct "$MAX_RAM_PCT" --gpu "$PROMPT" \
    </dev/null >"$log_file" 2>&1
  local run_exit=$?
  set -e
  if [[ "$run_exit" -ne 0 ]]; then
    echo "== RESULT_MARKER exit=$run_exit ($label generation failed -- see $log_file) ==" | tee -a "$RESULT_FILE"
    tail -40 "$log_file" | tee -a "$RESULT_FILE"
    exit "$run_exit"
  fi
  echo "== Generated text ($label) ==" | tee -a "$RESULT_FILE"
  extract_generated_text "$log_file" | tee -a "$RESULT_FILE"
}

run_generation "BEFORE (#101 not applied, $BEFORE_REF)" "$HOME/quern-before/target/release/quern" "$HOME/before.log"
run_generation "AFTER (#101 applied, $AFTER_REF)" "$HOME/quern-after/target/release/quern" "$HOME/after.log"

echo "== Summary: average direct-path step_ms, decode steps only (skipping each run's first line -- that's the prompt's own prefill, total_tn > 1, unaffected by #101) ==" | tee -a "$RESULT_FILE"
python3 - "$HOME/before.log" "$HOME/after.log" <<'PYEOF' | tee -a "$RESULT_FILE"
import json, sys

before_log, after_log = sys.argv[1], sys.argv[2]

def decode_step_ms(path):
    vals = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if '"message":"forward pass step"' not in line or '"path":"direct"' not in line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fields = rec.get("fields", {})
            if "step_ms" in fields:
                vals.append(fields["step_ms"])
    # First line is the prompt's own prefill (total_tn > 1) -- every
    # one after it is a single-token decode step (total_tn == 1).
    return vals[1:]

before_vals = decode_step_ms(before_log)
after_vals = decode_step_ms(after_log)
print(f"BEFORE: n={len(before_vals)} decode steps, avg step_ms={sum(before_vals)/len(before_vals) if before_vals else float('nan'):.2f}")
print(f"AFTER:  n={len(after_vals)} decode steps, avg step_ms={sum(after_vals)/len(after_vals) if after_vals else float('nan'):.2f}")
if before_vals and after_vals:
    b = sum(before_vals) / len(before_vals)
    a = sum(after_vals) / len(after_vals)
    speedup = b / a if a > 0 else float('nan')
    print(f"speedup (BEFORE/AFTER) = {speedup:.3f}x")
PYEOF

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
exit 0
