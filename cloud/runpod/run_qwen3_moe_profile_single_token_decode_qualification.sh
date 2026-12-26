#!/usr/bin/env bash
# Runs issue #103's profiling session: instrument and measure the
# single-request GPU decode path on real `Qwen3-30B-A3B` weights,
# instead of guessing at its ~13,700x gap from theoretical peak a
# third time (see docs/benchmarks/moe-single-token-batched-gemm.md for
# where that figure came from). See remote/qwen3_moe_profile_single_token_decode.sh
# for what actually runs on the pod and prints the breakdown.
#
# Unlike the grouped-expert/VRAM-check orchestrators, this one also
# downloads the raw JSON-trace log (not just the human-readable result
# file), since the per-step numbers in the result file are a summary
# over data that lives in that log -- keeping both lets a later
# question be answered from the raw trace without another cloud run.
#
# Usage: cloud/runpod/run_qwen3_moe_profile_single_token_decode_qualification.sh [branch-or-commit] [hf-repo] [max-tokens]
# Defaults to this local repo's current branch, Qwen/Qwen3-30B-A3B and 20 tokens.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MAX_TOKENS="${3:-20}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/qwen3-moe-profile-single-token-decode-runpod-$MODEL_TAG-$STAMP.txt"
LOCAL_LOG="$RESULTS_DIR/qwen3-moe-profile-single-token-decode-runpod-$MODEL_TAG-$STAMP.log"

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

echo "== Uploading remote/qwen3_moe_profile_single_token_decode.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/qwen3_moe_profile_single_token_decode.sh" "root@$PUBLIC_IP:~/qwen3_moe_profile_single_token_decode.sh"

echo "== Running it on the pod (model download alone is ~61GB for the 30B-A3B -- expect a while; the generation itself is foreground, not backgrounded, so no stdin-hang risk) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/qwen3_moe_profile_single_token_decode.sh && ~/qwen3_moe_profile_single_token_decode.sh '$BRANCH' '$MODEL_REPO' '$MAX_TOKENS'"
REMOTE_EXIT=$?

echo "== Downloading result summary and raw JSON-trace log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-moe-profile-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-moe-profile-run.log" "$LOCAL_LOG" || \
  echo "(could not download the raw trace log)" >&2

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT, raw log saved to $LOCAL_LOG ==" >&2
exit "$REMOTE_EXIT"
