#!/usr/bin/env bash
# Runs the CPU-vs-`--gpu` comparison for the MoE forward pass on real
# `Qwen3-30B-A3B` weights -- the "Still open" item
# docs/benchmarks/qwen3-moe-qualification.md left for last, now that the
# CPU-only path (run_qwen3_moe_qualification.sh) and the GPU dispatch's
# actual coverage of the MoE path (checked directly in src/qwen3.rs and
# src/gpu.rs, not assumed) are both confirmed. Same shape as
# run_qwen3_moe_qualification.sh -- same big container disk default, same
# positional args -- just a different remote script
# (remote/qwen3_moe_gpu_check.sh) and result-file naming.
#
# Usage: cloud/runpod/run_qwen3_moe_gpu_qualification.sh [branch-or-commit] [hf-repo]
# Defaults to this local repo's current branch and Qwen/Qwen3-30B-A3B.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/qwen3-moe-gpu-check-runpod-$MODEL_TAG-$STAMP.txt"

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

echo "== Uploading remote/qwen3_moe_gpu_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/qwen3_moe_gpu_check.sh" "root@$PUBLIC_IP:~/qwen3_moe_gpu_check.sh"

echo "== Running it on the pod (model download alone is ~61GB for the 30B-A3B, plus two full generations -- expect a while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/qwen3_moe_gpu_check.sh && ~/qwen3_moe_gpu_check.sh '$BRANCH' '$MODEL_REPO'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-qwen3-moe-gpu-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
