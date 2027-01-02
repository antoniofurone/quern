#!/usr/bin/env bash
# Issue #134 point 3 step 2's user-agreed first half: "test numerici
# su GPU" -- a numeric comparison of the new MXFP4-native GPU kernel
# (QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL=1) against the already-validated
# F32-cache fallback, on the same real `openai/gpt-oss-20b` checkpoint,
# on the actual RTX 4090 target hardware (provision.sh's own default
# GPU_ID -- not overridden here, since the user's next step, the A/B,
# is explicitly "sulla stessa 4090"). See
# remote/gpt_oss_mxfp4_native_kernel_validate.sh for the full
# reasoning and what actually runs on the pod, including the
# fallback-warning log check.
#
# Usage: cloud/runpod/run_gpt_oss_mxfp4_native_kernel_validate_qualification.sh [branch-or-commit]
# Defaults to this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/gpt-oss-mxfp4-native-kernel-runpod-$STAMP.txt"

# Just the one MXFP4 checkpoint this time (no BF16 mirror needed --
# the reference run reads the same on-disk checkpoint, just without
# the new kernel flag) plus the build and some headroom.
export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-60}"

echo "== Provisioning (branch under test: $BRANCH, GPU: ${GPU_ID:-default (RTX 4090)}, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

echo "== Uploading remote/gpt_oss_mxfp4_native_kernel_validate.sh (analyze_gpt_oss_logit_diff.py comes from the branch's own git clone, done on the pod) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpt_oss_mxfp4_native_kernel_validate.sh" "root@$PUBLIC_IP:~/gpt_oss_mxfp4_native_kernel_validate.sh"

echo "== Running it on the pod (one model download, one build, 4 prompts x 2 variants -- expect a while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_mxfp4_native_kernel_validate.sh && ~/gpt_oss_mxfp4_native_kernel_validate.sh '$BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result summary (everything readable is in this one file) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-mxfp4-native-kernel-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
