#!/usr/bin/env bash
# One-shot entry point for issue #61's cloud GPU correctness check:
# provisions the instance, waits for SSH, runs
# remote/gpu_matmul_check.sh on it, downloads the result, and *always*
# tears the instance down again on the way out -- success, test failure,
# or this script crashing partway through -- via the EXIT trap below, so
# a mistake here can't turn into an instance left running and billing by
# the hour. Prefer this over calling provision.sh/teardown.sh by hand.
#
# Usage: cloud/aws/run_gpu_qualification.sh [branch-or-commit]
# Defaults to this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/gpu-matmul-check-$STAMP.txt"

echo "== Provisioning (branch under test: $BRANCH) ==" >&2
set -e
"$SCRIPT_DIR/provision.sh"
set +e

# shellcheck source=/dev/null
source "$SCRIPT_DIR/.state/instance.env"

cleanup() {
  echo "== Tearing down instance $INSTANCE_ID (always runs, see this script's own comment) ==" >&2
  "$SCRIPT_DIR/teardown.sh"
}
trap cleanup EXIT

SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5"
echo "== Waiting for SSH on $PUBLIC_IP ==" >&2
for _ in $(seq 1 30); do
  if $SSH "ubuntu@$PUBLIC_IP" true 2>/dev/null; then
    break
  fi
  sleep 10
done
if ! $SSH "ubuntu@$PUBLIC_IP" true 2>/dev/null; then
  echo "SSH never came up after 5 minutes -- giving up (instance will still be torn down)." >&2
  exit 1
fi

echo "== Uploading remote/gpu_matmul_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -q \
  "$SCRIPT_DIR/remote/gpu_matmul_check.sh" "ubuntu@$PUBLIC_IP:~/gpu_matmul_check.sh"

echo "== Running it on the instance (this is the part that takes a few minutes: driver/cuBLAS package install, Rust toolchain install, then the actual build+test) ==" >&2
$SSH "ubuntu@$PUBLIC_IP" "chmod +x ~/gpu_matmul_check.sh && ~/gpu_matmul_check.sh '$BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -q \
  "ubuntu@$PUBLIC_IP:~/quern-gpu-qualify-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result file -- check $SSH 'ubuntu@$PUBLIC_IP' manually before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
