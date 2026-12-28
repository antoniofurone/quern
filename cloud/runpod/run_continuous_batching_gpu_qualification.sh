#!/usr/bin/env bash
# Runs issue #154's qualification: `--continuous-batching` and `--gpu`,
# together, for the first time -- every continuous-batching measurement
# so far (#64/#88/#90/#92) was CPU-only, every GPU measurement
# (#77/#111/#116/#118) was single-request/unbatched. See
# remote/continuous_batching_gpu_check.sh for what runs on the pod. Same
# provision/teardown shape as run_attention_gpu_qualification.sh/
# run_gpu_qualification.sh -- prefer this over calling provision.sh/
# teardown.sh by hand.
#
# Usage: cloud/runpod/run_continuous_batching_gpu_qualification.sh [branch]
# Default: branch=this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/continuous-batching-gpu-check-runpod-$STAMP.txt"

echo "== Provisioning (branch: $BRANCH) ==" >&2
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

echo "== Uploading remote/continuous_batching_gpu_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/continuous_batching_gpu_check.sh" "root@$PUBLIC_IP:~/continuous_batching_gpu_check.sh"

echo "== Running it on the pod (one release build, a model download, 4 server runs at 2 concurrency levels -- expect several minutes) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/continuous_batching_gpu_check.sh && ~/continuous_batching_gpu_check.sh '$BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-continuous-batching-gpu-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result file -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
