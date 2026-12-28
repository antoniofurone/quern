#!/usr/bin/env bash
# Issue #128: proves a real agent process on *this* machine can talk to
# `quern serve` running on a genuinely different machine (a RunPod pod),
# not just localhost -- every `examples/agents/` sample up to now only
# ever ran against a `quern serve` on 127.0.0.1. Provisions a pod (via
# provision.sh), starts `quern serve` there against a small ungated
# model (remote/agent_qualification_server.sh -- cheap/fast on purpose,
# this tests the serving/networking path, not model quality or
# throughput), opens an SSH *local* port-forward from this machine to
# the pod's quern serve port (never a public port -- see
# remote/agent_qualification_server.sh's own comment for why that's
# safe even though quern serve itself binds every interface), and runs
# examples/agents/lc/langchain_chat.py and
# examples/agents/adk/google_adk_chat.py from *this* machine against the
# tunneled endpoint via QUERN_BASE_URL/QUERN_MODEL (see
# examples/agents/.env.example) -- the same two scripts that already run
# against localhost today, unmodified in intent.
#
# Always tears the pod down and kills the SSH tunnel on the way out
# (success, failure, or this script crashing partway through), same
# convention as every other cloud/runpod/run_*.sh script.
#
# Usage: cloud/runpod/run_agent_qualification.sh [branch-or-commit]
# Defaults to this local repo's current branch. Needs a Python venv with
# examples/agents/lc/requirements.txt and
# examples/agents/adk/requirements.txt installed (see examples/agents/
# README.md) available as PYTHON_BIN (default: python3 on PATH).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_PORT="${REMOTE_PORT:-8100}"
LOCAL_PORT="${LOCAL_PORT:-18100}"
QUALIFY_MODEL="Qwen2.5-0.5B-Instruct"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/agent-remote-qualification-runpod-$STAMP.txt"

echo "== Provisioning (branch under test: $BRANCH) ==" >&2
set -e
"$SCRIPT_DIR/provision.sh"
set +e

# shellcheck source=/dev/null
source "$SCRIPT_DIR/.state/instance.env"

TUNNEL_PID=""
cleanup() {
  if [[ -n "$TUNNEL_PID" ]]; then
    echo "== Closing SSH tunnel (pid $TUNNEL_PID) ==" >&2
    kill "$TUNNEL_PID" 2>/dev/null || true
  fi
  echo "== Tearing down pod $POD_ID (always runs, see this script's own comment) ==" >&2
  "$SCRIPT_DIR/teardown.sh"
}
trap cleanup EXIT

# ssh and scp spell the port flag differently (-p vs -P) -- two
# separate option strings, not one shared between them.
SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -p $SSH_PORT"
SCP_OPTS="-i $KEY_FILE -o StrictHostKeyChecking=accept-new -P $SSH_PORT"

{
  echo "== $(date -u +%FT%TZ) =="
  echo "pod=$POD_ID branch=$BRANCH remote_port=$REMOTE_PORT local_port=$LOCAL_PORT model=$QUALIFY_MODEL"
} | tee "$LOCAL_RESULT"

echo "== Uploading remote/agent_qualification_server.sh ==" >&2
scp $SCP_OPTS -q \
  "$SCRIPT_DIR/remote/agent_qualification_server.sh" "root@$PUBLIC_IP:~/agent_qualification_server.sh"

echo "== Running it on the pod (build + model download + quern serve startup -- takes a few minutes) ==" | tee -a "$LOCAL_RESULT" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/agent_qualification_server.sh && ~/agent_qualification_server.sh '$BRANCH' '$REMOTE_PORT'" 2>&1 | tee -a "$LOCAL_RESULT"
SERVER_EXIT=${PIPESTATUS[0]}
if [[ "$SERVER_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$SERVER_EXIT (remote quern serve never came up -- see log above) ==" | tee -a "$LOCAL_RESULT"
  exit "$SERVER_EXIT"
fi

echo "== Opening SSH local port-forward: 127.0.0.1:$LOCAL_PORT -> pod's 127.0.0.1:$REMOTE_PORT (never a public port -- see remote/agent_qualification_server.sh) ==" | tee -a "$LOCAL_RESULT" >&2
$SSH -N -f -L "$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" "root@$PUBLIC_IP"
# -f backgrounds ssh itself after auth; find the forked process by its
# listening port rather than trusting $! (which would be this shell's
# own subshell, not the backgrounded ssh).
sleep 1
TUNNEL_PID=$(lsof -ti tcp:"$LOCAL_PORT" -sTCP:LISTEN 2>/dev/null | head -1)
if [[ -z "$TUNNEL_PID" ]]; then
  echo "== RESULT_MARKER exit=1 (could not find the tunnel's listening process on port $LOCAL_PORT) ==" | tee -a "$LOCAL_RESULT"
  exit 1
fi

echo "== Waiting for the tunnel to answer /health ==" | tee -a "$LOCAL_RESULT" >&2
TUNNEL_READY=1
for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$LOCAL_PORT/health" >/dev/null 2>&1; then
    echo "tunnel healthy after ${i}s" | tee -a "$LOCAL_RESULT"
    TUNNEL_READY=0
    break
  fi
  sleep 1
done
if [[ "$TUNNEL_READY" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=1 (tunnel never answered /health) ==" | tee -a "$LOCAL_RESULT"
  exit 1
fi

# QUERN_BASE_URL/QUERN_MODEL exported here win over any examples/agents/.env
# a developer has in place: python-dotenv's load_dotenv() never overrides
# an already-set environment variable by default (see
# examples/agents/README.md). No .env file is read or written by this
# script.
export QUERN_BASE_URL="http://127.0.0.1:$LOCAL_PORT/v1"
export QUERN_MODEL="$QUALIFY_MODEL"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-unused}"

echo "== Running lc/langchain_chat.py against the tunnel ==" | tee -a "$LOCAL_RESULT" >&2
LC_EXIT=0
( cd "$REPO_ROOT/examples/agents/lc" && "$PYTHON_BIN" langchain_chat.py ) 2>&1 | tee -a "$LOCAL_RESULT"
LC_EXIT=${PIPESTATUS[0]}
echo "lc/langchain_chat.py exit=$LC_EXIT" | tee -a "$LOCAL_RESULT"

echo "== Running adk/google_adk_chat.py against the tunnel (wall-clock bounded -- see ADK_TIMEOUT below) ==" | tee -a "$LOCAL_RESULT" >&2
# quern_agent (imported by google_adk_chat.py) carries a get_weather tool,
# and ADK's own executor loops tool calls automatically with no bound of
# its own -- confirmed to be able to run forever on a small model that
# never settles on a final answer instead of calling the tool again (see
# examples/agents/README.md's "A real limitation found while testing the
# full loop"). This plain single-turn prompt doesn't ask about weather,
# but confirmed live that this model calls the tool anyway (hallucinating
# a city) -- a genuine, correctly-completing tool-call round-trip on
# Qwen2.5-0.5B-Instruct (this script's own qualification model), not the
# forever-loop failure mode, but still three consecutive local runs timed
# at 35s/36s/72s for the exact same request -- real variance, not one
# outlier, and well past this request's few-seconds latency with no tool
# attached. 120s default leaves real margin above the worst of those
# three; `timeout`'s exit 124 below is the actual backstop regardless --
# this pod bills by the hour whether or not the script in front of it is
# still making progress.
ADK_TIMEOUT="${ADK_TIMEOUT:-120}"
ADK_EXIT=0
( cd "$REPO_ROOT/examples/agents/adk" && timeout "${ADK_TIMEOUT}s" "$PYTHON_BIN" google_adk_chat.py ) 2>&1 | tee -a "$LOCAL_RESULT"
ADK_EXIT=${PIPESTATUS[0]}
if [[ "$ADK_EXIT" -eq 124 ]]; then
  echo "adk/google_adk_chat.py timed out after ${ADK_TIMEOUT}s -- likely the known small-model tool-call loop, not a wiring failure" | tee -a "$LOCAL_RESULT"
fi
echo "adk/google_adk_chat.py exit=$ADK_EXIT" | tee -a "$LOCAL_RESULT"

OVERALL_EXIT=0
if [[ "$LC_EXIT" -ne 0 || "$ADK_EXIT" -ne 0 ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (langchain=$LC_EXIT adk=$ADK_EXIT) ==" | tee -a "$LOCAL_RESULT"
echo "== Done: log saved to $LOCAL_RESULT ==" >&2
exit "$OVERALL_EXIT"
