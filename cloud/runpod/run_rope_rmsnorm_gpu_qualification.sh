#!/usr/bin/env bash
# Runs issue #163's qualification: the new GPU RoPE/RMSNorm kernels'
# correctness tests, plus a before/after decode-throughput comparison
# against a base branch that already has #153's GPU attention kernel but
# still runs RoPE/RMSNorm on the CPU. Same provision/ssh/scp/teardown
# shape as run_attention_gpu_qualification.sh (issue #153) -- just a
# different remote script (remote/rope_rmsnorm_gpu_check.sh) and
# result-file naming.
#
# Usage: cloud/runpod/run_rope_rmsnorm_gpu_qualification.sh [base-branch] [new-branch]
# Defaults: base-branch=main, new-branch=this repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BASE_BRANCH="${1:-main}"
NEW_BRANCH="${2:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/rope-rmsnorm-gpu-check-runpod-$STAMP.txt"

echo "== Provisioning (base: $BASE_BRANCH, new: $NEW_BRANCH) ==" >&2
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

echo "== Uploading remote/rope_rmsnorm_gpu_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/rope_rmsnorm_gpu_check.sh" "root@$PUBLIC_IP:~/rope_rmsnorm_gpu_check.sh"

echo "== Running it on the pod ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/rope_rmsnorm_gpu_check.sh && ~/rope_rmsnorm_gpu_check.sh '$BASE_BRANCH' '$NEW_BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-rope-rmsnorm-gpu-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
