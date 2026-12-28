#!/usr/bin/env bash
# Runs issue #153's decode-throughput comparison a second time, on a
# much bigger MoE model (default Qwen/Qwen3-30B-A3B) instead of the
# dense Qwen3-0.6B run_attention_gpu_qualification.sh already covers --
# does the GPU attention kernel's win still show up once per-expert
# routing/SwiGLU matmuls (already GPU-bound in both branches) dominate
# per-token cost? Same shape as run_qwen3_moe_gpu_qualification.sh --
# same big container disk default, same provision/ssh/scp/teardown
# pattern -- just a different remote script
# (remote/attention_gpu_check_qwen3_moe.sh) and result-file naming.
# Kernel correctness and the continuous-batching concurrency check are
# NOT re-run here: both already verified on real hardware against
# Qwen3-0.6B (docs/benchmarks/gpu-attention-kernel.md) and don't depend
# on model size.
#
# Usage: cloud/runpod/run_attention_gpu_moe_qualification.sh [base-branch] [new-branch] [hf-repo]
# Defaults: base-branch=main, new-branch=this repo's current branch,
# hf-repo=Qwen/Qwen3-30B-A3B.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BASE_BRANCH="${1:-main}"
NEW_BRANCH="${2:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${3:-Qwen/Qwen3-30B-A3B}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/attention-gpu-check-moe-runpod-$STAMP.txt"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-150}"

echo "== Provisioning (base: $BASE_BRANCH, new: $NEW_BRANCH, model: $MODEL_REPO, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

echo "== Uploading remote/attention_gpu_check_qwen3_moe.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/attention_gpu_check_qwen3_moe.sh" "root@$PUBLIC_IP:~/attention_gpu_check_qwen3_moe.sh"

echo "== Running it on the pod (model download alone is ~61GB for the 30B-A3B, plus two release builds and two generations -- expect a while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/attention_gpu_check_qwen3_moe.sh && ~/attention_gpu_check_qwen3_moe.sh '$BASE_BRANCH' '$NEW_BRANCH' '$MODEL_REPO'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-attention-gpu-moe-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
