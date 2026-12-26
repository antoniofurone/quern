#!/usr/bin/env bash
# Issue #101's own real-hardware verification: does batching one lone
# decode step's `num_experts_per_tok` selected experts into a single
# `cublasSgemmBatched` call (instead of `num_experts_per_tok` sequential
# matmul calls) produce correct numbers and actually speed up real
# `Qwen3-30B-A3B` decoding -- the one thing this project's own GPU-less
# dev machine can't check either way. See
# remote/qwen3_moe_single_token_batched_check.sh's own comment for the
# two-part method (correctness on Qwen3-0.6B, throughput on
# Qwen3-30B-A3B). Same provisioning/teardown shape as the other
# run_*_qualification.sh scripts here.
#
# Usage: cloud/runpod/run_qwen3_moe_single_token_batched_qualification.sh <before-ref> <after-ref> [hf-repo]
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BEFORE_REF="${1:?usage: run_qwen3_moe_single_token_batched_qualification.sh <before-ref> <after-ref> [hf-repo]}"
AFTER_REF="${2:?usage: run_qwen3_moe_single_token_batched_qualification.sh <before-ref> <after-ref> [hf-repo]}"
MODEL_REPO="${3:-Qwen/Qwen3-30B-A3B}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/qwen3-moe-single-token-batched-check-runpod-$MODEL_TAG-$STAMP.txt"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-150}"

echo "== Provisioning (before: $BEFORE_REF, after: $AFTER_REF, model: $MODEL_REPO, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

echo "== Uploading remote/qwen3_moe_single_token_batched_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/qwen3_moe_single_token_batched_check.sh" "root@$PUBLIC_IP:~/qwen3_moe_single_token_batched_check.sh"

echo "== Running it on the pod (two builds, two downloads, a correctness test plus two generations -- expect a while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/qwen3_moe_single_token_batched_check.sh && ~/qwen3_moe_single_token_batched_check.sh '$BEFORE_REF' '$AFTER_REF' '$MODEL_REPO'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-moe-single-token-batched-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
