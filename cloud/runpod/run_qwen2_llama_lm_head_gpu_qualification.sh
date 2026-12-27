#!/usr/bin/env bash
# Runs issue #125's qualification: once llama.rs/qwen2.rs's tied-embedding
# lm_head routes through the same GPU-capable matmul as every other
# weight (PR #126), does --gpu still produce correct output, and what's
# the real cost/VRAM impact of caching the whole embedding table on the
# GPU for the first time -- a question PR #126 left open since it was
# written on a machine with no CUDA device. Builds and runs both the
# base branch and the PR branch on the same pod for an apples-to-apples
# comparison. Same provision/teardown shape as
# run_qwen2_llama_gpu_qualification.sh (issue #85) -- prefer this over
# calling provision.sh/teardown.sh by hand.
#
# Llama-3.2-1B and Llama-3.1-8B (the latter added for issue #132, to
# close the gap performance-summary.md flagged: #125/#126's own run
# never covered the 8B size) are both gated: this script scp's the
# local machine's own ~/.cache/huggingface/token to the pod (over the
# already-authenticated SSH connection) before running the remote
# script, and the remote script removes it once both downloads are
# done. Needs that token file to already exist locally with an accepted
# license for both repos -- see the README's "Downloading a model"
# section if it doesn't. Llama-3.1-8B's own access grant can lag behind
# acceptance (see gpu_forward_pass_check_qwen2_llama.sh's doc comment,
# issue #85); the remote script skips just that model, not the whole
# run, if its download fails.
#
# Usage: cloud/runpod/run_qwen2_llama_lm_head_gpu_qualification.sh [base-branch] [pr-branch]
# Defaults to "main" and this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BASE_BRANCH="${1:-main}"
PR_BRANCH="${2:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/gpu-lm-head-qwen2-llama-check-runpod-$STAMP.txt"

if [[ ! -f "$HF_TOKEN_FILE" ]]; then
  echo "error: $HF_TOKEN_FILE not found -- needed to download the gated Llama-3.2-1B on the pod. Accept the license on huggingface.co and run 'huggingface-cli login' (or set HF_TOKEN_FILE to another path) first. See the README's 'Downloading a model' section." >&2
  exit 1
fi

echo "== Provisioning (base=$BASE_BRANCH, pr=$PR_BRANCH) ==" >&2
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

echo "== Uploading remote/gpu_lm_head_check_qwen2_llama.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpu_lm_head_check_qwen2_llama.sh" "root@$PUBLIC_IP:~/gpu_lm_head_check_qwen2_llama.sh"

echo "== Uploading the local HF token for Llama-3.2-1B's gated download (removed on the pod once used) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$HF_TOKEN_FILE" "root@$PUBLIC_IP:~/.hf_token"

echo "== Running it on the pod (three model downloads + two release builds + 10 CLI runs -- plain, --quantize, and Llama-3.1-8B plain -- with VRAM sampling -- expect several minutes, longer than before #132) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpu_lm_head_check_qwen2_llama.sh && ~/gpu_lm_head_check_qwen2_llama.sh '$BASE_BRANCH' '$PR_BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log and VRAM time series ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpu-lm-head-qwen2-llama-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
for f in quern-gpu-lm-head-memlog-base-qwen2.csv quern-gpu-lm-head-memlog-pr-qwen2.csv \
         quern-gpu-lm-head-memlog-base-llama.csv quern-gpu-lm-head-memlog-pr-llama.csv \
         quern-gpu-lm-head-memlog-base-qwen2-quant.csv quern-gpu-lm-head-memlog-pr-qwen2-quant.csv \
         quern-gpu-lm-head-memlog-base-llama-quant.csv quern-gpu-lm-head-memlog-pr-llama-quant.csv \
         quern-gpu-lm-head-memlog-base-llama8b.csv quern-gpu-lm-head-memlog-pr-llama8b.csv; do
  scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
    "root@$PUBLIC_IP:~/$f" "$RESULTS_DIR/${f%.csv}-$STAMP.csv" || \
    echo "(could not download $f)" >&2
done

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
