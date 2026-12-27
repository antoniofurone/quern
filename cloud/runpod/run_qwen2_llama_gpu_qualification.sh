#!/usr/bin/env bash
# Runs issue #85's qualification: once GpuMatmul is wired into Qwen2.5's
# and Llama 3.2's forward passes (mirroring Qwen3's #77 wiring), does
# --gpu produce the same tokens as the CPU path on both, and is the
# per-call host<->device transfer cost worth paying? Also answers a
# second question on the same pod: is --quantize actually slower than
# the default BF16 weight-cache once --gpu is active (Qwen2.5-0.5B
# only -- see remote/gpu_forward_pass_check_qwen2_llama.sh's own doc
# comment). Same provision/teardown shape as
# run_forward_pass_qualification.sh (issue #77) -- prefer this over
# calling provision.sh/teardown.sh by hand.
#
# Llama-3.2-1B is gated: this script scp's the local machine's own
# ~/.cache/huggingface/token to the pod (over the already-authenticated
# SSH connection) before running the remote script, and the remote
# script removes it once the download is done. Needs that token file to
# already exist locally with an accepted license for
# meta-llama/Llama-3.2-1B -- see the README's "Downloading a model"
# section if it doesn't.
#
# Usage: cloud/runpod/run_qwen2_llama_gpu_qualification.sh [branch-or-commit]
# Defaults to this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/gpu-forward-pass-qwen2-llama-check-runpod-$STAMP.txt"

if [[ ! -f "$HF_TOKEN_FILE" ]]; then
  echo "error: $HF_TOKEN_FILE not found -- needed to download the gated Llama-3.2-1B on the pod. Accept the license on huggingface.co and run 'huggingface-cli login' (or set HF_TOKEN_FILE to another path) first. See the README's 'Downloading a model' section." >&2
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

echo "== Uploading remote/gpu_forward_pass_check_qwen2_llama.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpu_forward_pass_check_qwen2_llama.sh" "root@$PUBLIC_IP:~/gpu_forward_pass_check_qwen2_llama.sh"

echo "== Uploading the local HF token for Llama-3.2-1B's gated download (removed on the pod once used) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$HF_TOKEN_FILE" "root@$PUBLIC_IP:~/.hf_token"

echo "== Running it on the pod (three model downloads incl. an 8B Llama cut + release build + CLI runs x8 + qualify.py x5 -- expect several minutes, longer than #77's own single-model run) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpu_forward_pass_check_qwen2_llama.sh && ~/gpu_forward_pass_check_qwen2_llama.sh '$BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log and qualify.py reports ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpu-forward-pass-qwen2-llama-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
for f in quern-qualify-qwen2-cpu.json quern-qualify-qwen2-gpu.json quern-qualify-qwen2-quantize.json quern-qualify-llama-cpu.json quern-qualify-llama-gpu.json; do
  scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
    "root@$PUBLIC_IP:~/$f" "$RESULTS_DIR/${f%.json}-$STAMP.json" || \
    echo "(could not download $f)" >&2
done

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
