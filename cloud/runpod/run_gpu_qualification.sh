#!/usr/bin/env bash
# RunPod equivalent of ../aws/run_gpu_qualification.sh and
# ../gcp/run_gpu_qualification.sh. Provisions, waits for SSH (handled by
# provision.sh's own --wait --wait-for ssh), runs
# remote/gpu_matmul_check.sh on the pod, downloads the result, and
# *always* tears the pod down on the way out (success, test failure, or
# this script crashing partway through) via the EXIT trap below. Prefer
# this over calling provision.sh/teardown.sh by hand.
#
# Usage: cloud/runpod/run_gpu_qualification.sh [branch-or-commit]
# Defaults to this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/gpu-matmul-check-runpod-$STAMP.txt"

echo "== Provisioning (branch under test: $BRANCH) ==" >&2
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

echo "== Uploading remote/gpu_matmul_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpu_matmul_check.sh" "root@$PUBLIC_IP:~/gpu_matmul_check.sh"

echo "== Running it on the pod (this is the part that takes a few minutes: Rust toolchain install, then the actual build+test) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpu_matmul_check.sh && ~/gpu_matmul_check.sh '$BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpu-qualify-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result file -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
