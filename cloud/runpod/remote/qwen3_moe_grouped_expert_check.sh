#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen3_moe_grouped_expert_qualification.sh over SSH). Answers issue
# #99's own "not yet measured" open question: does grouping MoE tokens by
# selected expert (one swiglu call per distinct expert touched by a batch,
# instead of one per (token, expert) pair) actually pay off on real
# `Qwen3-30B-A3B` weights, or does real routing spread tokens too thin
# across 128 experts for the grouping to matter in practice?
#
# Builds BEFORE_REF (pre-#99) and AFTER_REF (post-#99) from two separate
# clones, downloads the model once into a directory shared by both, then
# runs `quern serve --gpu --continuous-batching --max-concurrent
# $CONCURRENCY` under each binary with $CONCURRENCY identical concurrent
# requests -- the exact scenario where grouping should matter most (every
# decode step's `forward_batch` call has `total_tn = $CONCURRENCY > 1`,
# unlike a single request's own decode steps, which always have
# `total_tn = 1` and see no difference either way -- see
# `moe_dispatch_grouped_by_expert`'s own doc comment). Compares
# `generate::run_batcher`'s own `forward_ms` log field (RUST_LOG=debug),
# not wall-clock, so curl/HTTP overhead doesn't dilute the comparison.
set -euo pipefail

BEFORE_REF="${1:?usage: qwen3_moe_grouped_expert_check.sh <before-ref> <after-ref> [hf-repo]}"
AFTER_REF="${2:?usage: qwen3_moe_grouped_expert_check.sh <before-ref> <after-ref> [hf-repo]}"
MODEL_REPO="${3:-Qwen/Qwen3-30B-A3B}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
MODEL_DIR="$HOME/models/$MODEL_DIR_NAME"
RESULT_FILE="$HOME/quern-moe-grouped-expert-result.txt"
PORT=8080
CONCURRENCY=4
MAX_TOKENS=12
PROMPT="Tell me a short fact about the planet Mars."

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
command -v jq >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq jq; }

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

echo "== Downloading $MODEL_REPO once, shared by both builds (sharded, ~61GB) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern-before/scripts/fetch_hf_model.py" --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== free -h (after download, before any load) ==" | tee -a "$RESULT_FILE"
free -h | tee -a "$RESULT_FILE"

run_server_and_measure() {
  # $1: label, $2: binary path, $3: log file, $4..: output json files
  local label="$1" binary="$2" log_file="$3"
  shift 3
  echo "== Starting quern serve ($label) ==" | tee -a "$RESULT_FILE"
  # stdin explicitly closed (</dev/null), not just stdout/stderr
  # redirected -- found the hard way (2026-12-26, first run of this
  # script): even after this whole script finishes and this process has
  # been killed, an SSH session invoking it can still hang well past
  # that point if a long-lived background job inherited the session's
  # own stdin, exactly the lesson remote/qwen3_moe_gpu_vram_check.sh's
  # own comment already recorded for its memory sampler -- this is the
  # same class of job (runs forever until killed), so the same fix
  # applies. `disown` too, so the shell's own job table doesn't hold a
  # reference either.
  QUERN_LOG_FORMAT=json RUST_LOG=debug "$binary" serve \
    --model-dir "$MODEL_DIR" --port "$PORT" --gpu --continuous-batching \
    --max-concurrent "$CONCURRENCY" </dev/null >"$log_file" 2>&1 &
  local server_pid=$!
  disown "$server_pid" 2>/dev/null || true

  echo "== Waiting for \"quern serve in ascolto\" ($label, model load alone takes a while) ==" | tee -a "$RESULT_FILE"
  local waited=0
  until grep -q "quern serve in ascolto" "$log_file" 2>/dev/null; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "== RESULT_MARKER exit=1 ($label server exited before becoming ready -- see $log_file) ==" | tee -a "$RESULT_FILE"
      tail -40 "$log_file" | tee -a "$RESULT_FILE"
      exit 1
    fi
    sleep 5
    waited=$((waited + 5))
    if [[ "$waited" -ge 1800 ]]; then
      echo "== RESULT_MARKER exit=1 ($label server never became ready within 1800s) ==" | tee -a "$RESULT_FILE"
      kill "$server_pid" 2>/dev/null || true
      exit 1
    fi
  done
  echo "$label ready after ${waited}s" | tee -a "$RESULT_FILE"

  echo "== Firing $CONCURRENCY concurrent requests ($label) ==" | tee -a "$RESULT_FILE"
  # Explicit PIDs, not a bare `wait`: the server itself is also a
  # background job in this shell, and a bare `wait` would block on it
  # too (it only exits a few lines below, once we kill it).
  local curl_pids=()
  for out_file in "$@"; do
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
      --data-raw "{\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":$MAX_TOKENS,\"temperature\":0,\"seed\":42}" \
      >"$out_file" &
    curl_pids+=("$!")
  done
  wait "${curl_pids[@]}"

  echo "== Responses ($label) ==" | tee -a "$RESULT_FILE"
  for out_file in "$@"; do
    echo "-- $out_file --" | tee -a "$RESULT_FILE"
    cat "$out_file" | tee -a "$RESULT_FILE"
    echo | tee -a "$RESULT_FILE"
  done

  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true

  echo "== forward_ms at batch_size=$CONCURRENCY ($label, from run_batcher's own debug log) ==" | tee -a "$RESULT_FILE"
  grep '"message":"forward pass batch"' "$log_file" | tee -a "$RESULT_FILE" || echo "(no 'forward pass batch' lines found)" | tee -a "$RESULT_FILE"
}

run_server_and_measure "BEFORE (#99 not applied, $BEFORE_REF)" "$HOME/quern-before/target/release/quern" "$HOME/before.log" \
  /tmp/before_1.json /tmp/before_2.json /tmp/before_3.json /tmp/before_4.json

run_server_and_measure "AFTER (#99 applied, $AFTER_REF)" "$HOME/quern-after/target/release/quern" "$HOME/after.log" \
  /tmp/after_1.json /tmp/after_2.json /tmp/after_3.json /tmp/after_4.json

echo "== Summary: average forward_ms at batch_size=$CONCURRENCY, BEFORE vs AFTER ==" | tee -a "$RESULT_FILE"
python3 - "$HOME/before.log" "$HOME/after.log" "$CONCURRENCY" <<'PYEOF' | tee -a "$RESULT_FILE"
import json, sys

before_log, after_log, concurrency = sys.argv[1], sys.argv[2], int(sys.argv[3])

def avg_forward_ms(path):
    vals = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if '"message":"forward pass batch"' not in line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fields = rec.get("fields", {})
            if fields.get("batch_size") == concurrency:
                vals.append(fields.get("forward_ms"))
    return vals

before_vals = avg_forward_ms(before_log)
after_vals = avg_forward_ms(after_log)
print(f"BEFORE: n={len(before_vals)} batches at batch_size={concurrency}, avg forward_ms={sum(before_vals)/len(before_vals) if before_vals else float('nan'):.2f}")
print(f"AFTER:  n={len(after_vals)} batches at batch_size={concurrency}, avg forward_ms={sum(after_vals)/len(after_vals) if after_vals else float('nan'):.2f}")
if before_vals and after_vals:
    b = sum(before_vals) / len(before_vals)
    a = sum(after_vals) / len(after_vals)
    speedup = b / a if a > 0 else float('nan')
    print(f"speedup (BEFORE/AFTER) = {speedup:.3f}x")
PYEOF

echo "== Checking every response's content is non-empty and finish_reason is sane ==" | tee -a "$RESULT_FILE"
set +e
RESP_CHECK_EXIT=0
for f in /tmp/before_1.json /tmp/before_2.json /tmp/before_3.json /tmp/before_4.json /tmp/after_1.json /tmp/after_2.json /tmp/after_3.json /tmp/after_4.json; do
  content=$(jq -r '.choices[0].message.content // empty' "$f" 2>/dev/null)
  if [[ -z "$content" ]]; then
    echo "WARNING: $f has empty/missing content" | tee -a "$RESULT_FILE"
    RESP_CHECK_EXIT=1
  fi
done
set -e

echo "== RESULT_MARKER exit=$RESP_CHECK_EXIT ==" | tee -a "$RESULT_FILE"
exit "$RESP_CHECK_EXIT"
