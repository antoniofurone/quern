#!/usr/bin/env bash
# Runs issue #77's qualification: once GpuMatmul is wired into a real
# forward pass (qwen3.rs), does --gpu produce the same tokens as the CPU
# path on an actual device, and is the per-call host<->device transfer
# cost worth paying? See docs/benchmarks/gpu-wired-forward-pass.md for
# the full question this answers, and remote/gpu_forward_pass_check.sh
# for what actually runs on the pod. Same provision/teardown shape as
# run_gpu_qualification.sh (issue #61's bare matmul-kernel check) --
# prefer this over calling provision.sh/teardown.sh by hand.
#
# Usage: cloud/runpod/run_forward_pass_qualification.sh [branch-or-commit]
# Defaults to this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/gpu-forward-pass-check-runpod-$STAMP.txt"
LOCAL_QUALIFY_CPU="$RESULTS_DIR/gpu-forward-pass-qualify-cpu-runpod-$STAMP.json"
LOCAL_QUALIFY_GPU="$RESULTS_DIR/gpu-forward-pass-qualify-gpu-runpod-$STAMP.json"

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

echo "== Uploading remote/gpu_forward_pass_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpu_forward_pass_check.sh" "root@$PUBLIC_IP:~/gpu_forward_pass_check.sh"

echo "== Running it on the pod (model download + release build + CLI runs + qualify.py x2 -- expect several minutes) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpu_forward_pass_check.sh && ~/gpu_forward_pass_check.sh '$BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log and qualify.py reports ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpu-forward-pass-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-qualify-cpu.json" "$LOCAL_QUALIFY_CPU" || \
  echo "(could not download the CPU qualify.py report)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-qualify-gpu.json" "$LOCAL_QUALIFY_GPU" || \
  echo "(could not download the --gpu qualify.py report)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
