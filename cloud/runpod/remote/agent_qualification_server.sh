#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# ../run_agent_qualification.sh over SSH, not meant to be run by hand
# unless debugging that script). Issue #128: builds quern, downloads a
# small *ungated* instruct model (no HF token plumbing needed -- this
# check is about the network hop between an agent process and a remote
# `quern serve`, not model quality or throughput, so the cheapest model
# with a real chat_template is the right pick), and starts `quern serve`
# in the background, waiting on this pod's own /health until it answers
# before returning -- by the time this script's SSH command exits, the
# orchestrator can open its SSH tunnel and immediately get a real answer
# through it.
#
# quern serve has no --host flag (binds 0.0.0.0, "su tutte le
# interfacce" per its own usage text) -- that's fine here specifically
# because the orchestrator's provision.sh (unchanged, same as every
# other cloud/runpod script) only requests `--ports "22/tcp"` on pod
# create. RunPod has no per-port firewall rule to configure (see this
# directory's own README, "No security-group/firewall concept at all"):
# it simply never proxies a port to the public IP unless that port was
# named at creation time, so this one stays reachable only from inside
# the pod (i.e. through the orchestrator's SSH tunnel) despite binding
# every interface -- never a second public-facing port next to SSH, per
# this project's README "Goals and non-goals" (quern serve checks no
# API key and is never meant to be exposed as a public API).
set -euo pipefail

BRANCH="${1:?usage: agent_qualification_server.sh <git-branch-or-commit> <port>}"
PORT="${2:?usage: agent_qualification_server.sh <git-branch-or-commit> <port>}"
MODEL_DIR="models/Qwen2.5-0.5B-Instruct"
RESULT_FILE="$HOME/quern-agent-qualify-server-result.txt"

{
  echo "== $(date -u +%FT%TZ) =="
} | tee "$RESULT_FILE"

echo "== Installing Rust (rustup, stable) ==" | tee -a "$RESULT_FILE"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
source "$HOME/.cargo/env"
rustc --version | tee -a "$RESULT_FILE"

echo "== Cloning quern @ $BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern"
cd "$HOME/quern"
git rev-parse HEAD | tee -a "$RESULT_FILE"

command -v python3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3; }

echo "== Downloading Qwen2.5-0.5B-Instruct (ungated -- no HF token needed for this check) ==" | tee -a "$RESULT_FILE"
set +e
python3 scripts/fetch_hf_model.py --repo Qwen/Qwen2.5-0.5B-Instruct --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"
FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$FETCH_EXIT (model download failed) ==" | tee -a "$RESULT_FILE"
  exit "$FETCH_EXIT"
fi

echo "== cargo build --release ==" | tee -a "$RESULT_FILE"
set +e
cargo build --release 2>&1 | tee -a "$RESULT_FILE"
BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BUILD_EXIT (build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BUILD_EXIT"
fi

echo "== Starting quern serve on port $PORT (background) ==" | tee -a "$RESULT_FILE"
nohup ./target/release/quern serve --model-dir "$MODEL_DIR" --port "$PORT" > "$HOME/quern-serve.log" 2>&1 &
echo $! > "$HOME/quern-serve.pid"

echo "== Waiting for /health ==" | tee -a "$RESULT_FILE"
for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "healthy after ${i}s" | tee -a "$RESULT_FILE"
    echo "== RESULT_MARKER exit=0 (server ready) ==" | tee -a "$RESULT_FILE"
    exit 0
  fi
  sleep 1
done

echo "quern serve never became healthy -- log:" | tee -a "$RESULT_FILE"
cat "$HOME/quern-serve.log" | tee -a "$RESULT_FILE"
echo "== RESULT_MARKER exit=1 (server never became healthy) ==" | tee -a "$RESULT_FILE"
exit 1
