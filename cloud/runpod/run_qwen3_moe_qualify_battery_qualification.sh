#!/usr/bin/env bash
# Runs issue #86's qualification: the full `qualify.py` quality battery
# (not just a single short generation) against real `Qwen3-30B-A3B`
# weights, now that #99/#101/#111/#116's batched native-BF16 GPU GEMM
# work makes ~8-10 decode tok/s practical instead of CPU's ~0.1-0.3 --
# see remote/qwen3_moe_qualify_battery_check.sh's own header comment
# for the full chain of issues this depends on. Same provision/teardown
# shape as the other Qwen3-30B-A3B orchestrators here -- a much bigger
# container disk than provision.sh's own default (the model alone is
# ~61GB), via CONTAINER_DISK_GB exported before calling provision.sh.
#
# Usage: cloud/runpod/run_qwen3_moe_qualify_battery_qualification.sh [branch-or-commit] [hf-repo]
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
LOCAL_RESULT="$RESULTS_DIR/qwen3-moe-qualify-battery-runpod-$MODEL_TAG-$STAMP.txt"
LOCAL_REPORT="$RESULTS_DIR/qwen3-moe-qualify-battery-runpod-$MODEL_TAG-$STAMP.json"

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

SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p $SSH_PORT"

echo "== Uploading remote/qwen3_moe_qualify_battery_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/qwen3_moe_qualify_battery_check.sh" "root@$PUBLIC_IP:~/qwen3_moe_qualify_battery_check.sh"

echo "== Running it on the pod (model download alone is ~61GB -- expect a while; then build + 6-prompt qualify.py battery + tool-call round trip over --gpu) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/qwen3_moe_qualify_battery_check.sh && ~/qwen3_moe_qualify_battery_check.sh '$BRANCH' '$MODEL_REPO'"
REMOTE_EXIT=$?

echo "== Downloading result summary and the qualify.py JSON report ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-moe-qualify-battery-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-moe-qualify-battery-report.json" "$LOCAL_REPORT" || \
  echo "(could not download the qualify.py JSON report)" >&2

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT, report saved to $LOCAL_REPORT ==" >&2
exit "$REMOTE_EXIT"
