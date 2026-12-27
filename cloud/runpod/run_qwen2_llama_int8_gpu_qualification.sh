#!/usr/bin/env bash
# Runs issue #118's real-hardware verification: GpuMatmul::new real-device
# tests (gpu.rs's new int8 widening-kernel/cache/budget-sharing tests,
# compiled but never run on a real CUDA device before this), then the
# actual throughput question -- does uploading int8 weights raw and
# widening on-device close the 3.3-3.7x --gpu --quantize slowdown
# gpu-wired-forward-pass-qwen2-llama.md measured, on both the smallest
# wired model (Qwen2.5-0.5B) and a larger, production-realistic one
# (Llama-3.1-8B-Instruct, same as #85's own large-cut addition)? Same provision/
# teardown shape as run_qwen2_llama_gpu_qualification.sh (issue #85) --
# prefer this over calling provision.sh/teardown.sh by hand.
#
# Llama-3.1-8B-Instruct is gated: this script scp's the local machine's own
# ~/.cache/huggingface/token to the pod (over the already-authenticated
# SSH connection) before running the remote script, and the remote
# script removes it once the download is done (or degrades to skipping
# that model's comparison on a 403 -- Meta's access grant can lag, same
# non-fatal posture as #85's own qualification).
#
# Usage: cloud/runpod/run_qwen2_llama_int8_gpu_qualification.sh [branch-or-commit]
# Defaults to this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/gpu-int8-check-qwen2-llama-runpod-$STAMP.txt"

if [[ ! -f "$HF_TOKEN_FILE" ]]; then
  echo "error: $HF_TOKEN_FILE not found -- needed to download the gated Llama-3.1-8B-Instruct on the pod. Accept the license on huggingface.co and run 'huggingface-cli login' (or set HF_TOKEN_FILE to another path) first. See the README's 'Downloading a model' section." >&2
  exit 1
fi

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

echo "== Uploading remote/gpu_int8_check_qwen2_llama.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpu_int8_check_qwen2_llama.sh" "root@$PUBLIC_IP:~/gpu_int8_check_qwen2_llama.sh"

echo "== Uploading the local HF token for Llama-3.1-8B-Instruct's gated download (removed on the pod once used) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$HF_TOKEN_FILE" "root@$PUBLIC_IP:~/.hf_token"

echo "== Running it on the pod (real-device test suite + release build + two model downloads + CLI runs x4 -- expect several minutes) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpu_int8_check_qwen2_llama.sh && ~/gpu_int8_check_qwen2_llama.sh '$BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpu-int8-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
