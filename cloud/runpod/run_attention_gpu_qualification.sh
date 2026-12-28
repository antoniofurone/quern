#!/usr/bin/env bash
# Runs issue #153's qualification: on real GPU hardware, does the new
# causal-GQA-attention kernel match the CPU reference, is it stable under
# `--continuous-batching` (Qwen3's concurrent-kernel-launch path), and
# how much decode throughput does it actually buy at a long context --
# see remote/attention_gpu_check.sh for what runs on the pod. Same
# provision/teardown shape as run_gpu_qualification.sh/
# run_forward_pass_qualification.sh -- prefer this over calling
# provision.sh/teardown.sh by hand.
#
# Usage: cloud/runpod/run_attention_gpu_qualification.sh [base-branch] [new-branch]
# Defaults: base-branch=main, new-branch=this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BASE_BRANCH="${1:-main}"
NEW_BRANCH="${2:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/attention-gpu-check-runpod-$STAMP.txt"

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

echo "== Uploading remote/attention_gpu_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/attention_gpu_check.sh" "root@$PUBLIC_IP:~/attention_gpu_check.sh"

echo "== Running it on the pod (two release builds, a model download, unit tests, two decode runs, a continuous-batching smoke check -- expect several minutes) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/attention_gpu_check.sh && ~/attention_gpu_check.sh '$BASE_BRANCH' '$NEW_BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-attention-gpu-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result file -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
