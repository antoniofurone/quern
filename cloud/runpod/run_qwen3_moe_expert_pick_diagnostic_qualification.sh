#!/usr/bin/env bash
# Runs issue #161's diagnostic: before writing any frequency-aware
# (GDSF-style) eviction policy for `BoundedCache` (#96), measure
# whether real MoE expert selection has exploitable frequency skew
# across several different prompts/topics, instead of guessing from a
# mechanism that merely sounds plausible -- see
# remote/qwen3_moe_expert_pick_diagnostic.sh for what actually runs on
# the pod and remote/analyze_expert_picks.py for how the skew numbers
# are computed.
#
# Mirrors run_qwen3_moe_profile_single_token_decode_qualification.sh's
# own structure (provision -> upload -> run -> download -> teardown),
# except it downloads one result summary plus one raw log *per
# prompt* (the remote script's own `quern-expert-pick-*.log` files),
# since the per-prompt skew numbers (not just the merged total) are
# part of what this diagnostic is checking.
#
# Usage: cloud/runpod/run_qwen3_moe_expert_pick_diagnostic_qualification.sh [branch-or-commit] [hf-repo] [max-tokens-per-prompt]
# Defaults to this local repo's current branch, Qwen/Qwen3-30B-A3B and 80 tokens/prompt.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MAX_TOKENS="${3:-80}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/qwen3-moe-expert-pick-diagnostic-runpod-$MODEL_TAG-$STAMP.txt"
LOCAL_LOG_DIR="$RESULTS_DIR/qwen3-moe-expert-pick-diagnostic-runpod-$MODEL_TAG-$STAMP-logs"
mkdir -p "$LOCAL_LOG_DIR"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-150}"

echo "== Provisioning (branch under test: $BRANCH, model: $MODEL_REPO, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
set -e
"$SCRIPT_DIR/provision.sh"
set +e

# shellcheck source=/dev/null
source "$SCRIPT_DIR/.state/instance.env"

cleanup() {
  echo "== Tearing down pod $POD_ID (always runs, see this script's own comment) ==" >&2
  "$SCRIPT_DIR/teardown.sh"
}
trap cleanup EXIT

SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -p $SSH_PORT"

echo "== Uploading remote/qwen3_moe_expert_pick_diagnostic.sh and remote/analyze_expert_picks.py ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/qwen3_moe_expert_pick_diagnostic.sh" "root@$PUBLIC_IP:~/qwen3_moe_expert_pick_diagnostic.sh"

echo "== Running it on the pod (model download alone is ~61GB for the 30B-A3B, then 8 separate prompt runs -- expect a while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/qwen3_moe_expert_pick_diagnostic.sh && ~/qwen3_moe_expert_pick_diagnostic.sh '$BRANCH' '$MODEL_REPO' '$MAX_TOKENS'"
REMOTE_EXIT=$?

echo "== Downloading result summary ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-expert-pick-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Downloading every per-prompt raw log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-expert-pick-*.log" "$LOCAL_LOG_DIR/" || \
  echo "(could not download per-prompt logs)" >&2

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT, per-prompt logs saved under $LOCAL_LOG_DIR ==" >&2
exit "$REMOTE_EXIT"
