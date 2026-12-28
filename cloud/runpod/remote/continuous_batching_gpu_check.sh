#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# ../run_continuous_batching_gpu_qualification.sh over SSH, not meant to
# be run by hand unless debugging that script). Issue #154: `--continuous-
# batching` and `--gpu` have never been measured together -- every
# continuous-batching number so far (#64/#88/#90/#92,
# docs/benchmarks/continuous-batching.md) was CPU-only, and every GPU
# number (#77/#111/#116/#118) was single-request, unbatched. This runs
# the *same* comparison #64 already made on CPU (`--continuous-batching`
# vs. plain `--max-concurrent`, at several concurrency levels, wall-clock
# for the whole group of concurrent requests to finish, plus a byte-
# identical correctness check across every response), just with `--gpu`
# added to both sides.
#
# One quern branch only (unlike the attention-kernel scripts): both
# `--continuous-batching` and `--gpu` already exist on main, there is no
# before/after code change here -- this measures a flag combination, not
# a kernel.
set -euo pipefail

BRANCH="${1:?usage: continuous_batching_gpu_check.sh <branch>}"
RESULT_FILE="$HOME/quern-continuous-batching-gpu-result.txt"
MODEL_DIR="$HOME/models/Qwen3-0.6B"
PORT=8099
PROMPT="Tell me a short fact about the planet Mars."
MAX_TOKENS=40
# Same two non-trivial levels #64's own CPU measurement used
# (docs/benchmarks/continuous-batching.md), so this result is directly
# comparable to that one, hardware difference aside.
CONCURRENCY_LEVELS=(3 6)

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
cd "$HOME/quern"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== Downloading Qwen3-0.6B (ungated, no token needed) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo Qwen/Qwen3-0.6B --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== cargo build --release --features gpu ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi
BIN="$HOME/quern/target/release/quern"

OVERALL_EXIT=0
declare -A WALL_SECONDS

run_group() {
  # $1: label (used in log text and as a results key), $2: extra quern
  # serve flags (unquoted, word-split on purpose), $3: concurrency level.
  local label="$1" extra_flags="$2" concurrency="$3"
  local log_file="$HOME/serve_${label}.log"

  echo "== Starting quern serve ($label, concurrency=$concurrency) ==" | tee -a "$RESULT_FILE"
  # stdin closed and the job disowned -- same reason
  # qwen3_moe_grouped_expert_check.sh's own comment gives: a background
  # server that inherits this SSH session's stdin can hang the session
  # past this script's own exit, even after the server itself is killed.
  QUERN_LOG_FORMAT=json RUST_LOG=debug "$BIN" serve \
    --model-dir "$MODEL_DIR" --port "$PORT" --gpu --max-concurrent "$concurrency" $extra_flags \
    </dev/null >"$log_file" 2>&1 &
  local server_pid=$!
  disown "$server_pid" 2>/dev/null || true

  local waited=0
  until grep -q "quern serve in ascolto" "$log_file" 2>/dev/null; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "== RESULT_MARKER exit=1 ($label server exited before becoming ready -- see $log_file) ==" | tee -a "$RESULT_FILE"
      tail -40 "$log_file" | tee -a "$RESULT_FILE"
      OVERALL_EXIT=1
      return 1
    fi
    sleep 1
    waited=$((waited + 1))
    if [[ "$waited" -ge 120 ]]; then
      echo "== RESULT_MARKER exit=1 ($label server never became ready within 120s) ==" | tee -a "$RESULT_FILE"
      kill "$server_pid" 2>/dev/null || true
      OVERALL_EXIT=1
      return 1
    fi
  done
  echo "$label ready after ${waited}s" | tee -a "$RESULT_FILE"

  echo "== Firing $concurrency concurrent, deterministic requests ($label) ==" | tee -a "$RESULT_FILE"
  local curl_pids=() out_files=()
  local i
  for ((i = 1; i <= concurrency; i++)); do
    local out_file="/tmp/${label}_${i}.json"
    out_files+=("$out_file")
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
      --data-raw "{\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":$MAX_TOKENS,\"temperature\":0,\"seed\":42}" \
      >"$out_file" &
    curl_pids+=("$!")
  done
  local start_ts end_ts
  start_ts=$(date +%s.%N)
  wait "${curl_pids[@]}"
  end_ts=$(date +%s.%N)
  local wall
  wall=$(python3 -c "print(f'{$end_ts - $start_ts:.2f}')")
  WALL_SECONDS["$label"]="$wall"
  echo "$label wall time: ${wall}s" | tee -a "$RESULT_FILE"

  echo "== Correctness: every response ($label) must be byte-identical ==" | tee -a "$RESULT_FILE"
  set +e
  python3 - "${out_files[@]}" <<'PYEOF' | tee -a "$RESULT_FILE"
import json, sys
contents = []
for path in sys.argv[1:]:
    with open(path) as f:
        data = json.load(f)
    contents.append(data["choices"][0]["message"]["content"])
    print(f"{path}: {len(contents[-1])} chars")
if len(set(contents)) == 1:
    print("MATCH: all responses byte-identical")
else:
    print("MISMATCH: responses differ")
    sys.exit(1)
PYEOF
  local correctness_exit=$?
  set -e
  if [[ "$correctness_exit" -ne 0 ]]; then
    OVERALL_EXIT=1
  fi

  echo "== forward_ms at batch_size=$concurrency ($label, from run_batcher's own debug log, if continuous-batching was on) ==" | tee -a "$RESULT_FILE"
  grep '"message":"forward pass batch"' "$log_file" | tee -a "$RESULT_FILE" || echo "(no 'forward pass batch' lines -- expected when --continuous-batching wasn't passed)" | tee -a "$RESULT_FILE"

  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  sleep 1
}

for concurrency in "${CONCURRENCY_LEVELS[@]}"; do
  run_group "unbatched_c${concurrency}" "" "$concurrency"
  run_group "batched_c${concurrency}" "--continuous-batching" "$concurrency"
done

echo "== Summary: wall time (s), unbatched vs --continuous-batching, both --gpu ==" | tee -a "$RESULT_FILE"
printf '%-12s %-12s %-12s\n' "concurrency" "unbatched" "batched" | tee -a "$RESULT_FILE"
for concurrency in "${CONCURRENCY_LEVELS[@]}"; do
  printf '%-12s %-12s %-12s\n' "$concurrency" "${WALL_SECONDS[unbatched_c${concurrency}]:-FAIL}" "${WALL_SECONDS[batched_c${concurrency}]:-FAIL}" | tee -a "$RESULT_FILE"
done

echo "== RESULT_MARKER exit=$OVERALL_EXIT ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
