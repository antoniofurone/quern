#!/usr/bin/env bash
# Runs issue #134 point 3 step 1's agreed "fermata successiva": loads
# the real `openai/gpt-oss-20b` MXFP4 checkpoint end to end for the
# first time (the decode math and loader wiring were already verified
# separately -- see weights/mxfp4.rs's module doc comment and commits
# ab4227d/ed289ac) and compares its logits, in both prefill and decode,
# against unsloth/gpt-oss-20b-BF16 (the already-reference-checked BF16
# mirror), across 4 prompts. --gpu, no --quantize, no
# QUERN_GPT_OSS_BF16_NATIVE_GEMM -- see remote/gpt_oss_mxfp4_e2e_validate.sh
# for the full reasoning and what actually runs on the pod.
#
# Usage: cloud/runpod/run_gpt_oss_mxfp4_e2e_validate_qualification.sh [branch-or-commit]
# Defaults to this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/gpt-oss-mxfp4-e2e-runpod-$STAMP.txt"

# Both checkpoints together (~38GB BF16 mirror + a much smaller 4-bit
# MXFP4 real one) plus the build and some headroom.
export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-150}"
export GPU_ID="${GPU_ID:-NVIDIA H100 80GB HBM3}"

echo "== Provisioning (branch under test: $BRANCH, GPU: $GPU_ID, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

echo "== Uploading remote/gpt_oss_mxfp4_e2e_validate.sh (analyze_gpt_oss_logit_diff.py comes from the branch's own git clone, done on the pod) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpt_oss_mxfp4_e2e_validate.sh" "root@$PUBLIC_IP:~/gpt_oss_mxfp4_e2e_validate.sh"

echo "== Running it on the pod (two model downloads, one build, 4 prompts x 2 checkpoints -- expect a while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_mxfp4_e2e_validate.sh && ~/gpt_oss_mxfp4_e2e_validate.sh '$BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result summary (everything readable is in this one file) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-mxfp4-e2e-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
