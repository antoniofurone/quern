#!/usr/bin/env bash
# Runs issue #153's decode-throughput comparison on `meta-llama/Llama-3.1-8B`
# -- the size the user flagged as the one that actually matters for real
# use, beyond the dense Qwen3-0.6B run_attention_gpu_qualification.sh
# already covers. Gated repo: scp's the local machine's own
# ~/.cache/huggingface/token to the pod (over the already-authenticated
# SSH connection) before running the remote script, same convention as
# run_qwen2_llama_gpu_qualification.sh; the remote script removes it
# once the download is done.
#
# Usage: cloud/runpod/run_attention_gpu_llama8b_qualification.sh [base-branch] [new-branch]
# Defaults: base-branch=main, new-branch=this repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BASE_BRANCH="${1:-main}"
NEW_BRANCH="${2:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/attention-gpu-check-llama8b-runpod-$STAMP.txt"

if [[ ! -f "$HF_TOKEN_FILE" ]]; then
  echo "error: $HF_TOKEN_FILE not found -- needed to download the gated Llama-3.1-8B. Accept the license on huggingface.co and run 'huggingface-cli login' (or set HF_TOKEN_FILE to another path) first." >&2
  exit 1
fi

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-60}"

echo "== Provisioning (base: $BASE_BRANCH, new: $NEW_BRANCH, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

echo "== Uploading remote/attention_gpu_check_llama8b.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/attention_gpu_check_llama8b.sh" "root@$PUBLIC_IP:~/attention_gpu_check_llama8b.sh"

echo "== Uploading the local HF token for Llama-3.1-8B's gated download (removed on the pod once used) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$HF_TOKEN_FILE" "root@$PUBLIC_IP:~/.hf_token"

echo "== Running it on the pod (gated model download + two release builds + two generations -- expect several minutes) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/attention_gpu_check_llama8b.sh && ~/attention_gpu_check_llama8b.sh '$BASE_BRANCH' '$NEW_BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-attention-gpu-llama8b-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
