#!/usr/bin/env bash
# Runs issue #134's performance follow-up: instrument and measure the
# single-request CPU or GPU decode path on real gpt-oss-20b weights,
# instead of guessing a fifth time at where the remaining ~150-200x gap
# from llama.cpp's real RTX 4090 number goes (see docs/models/gpt-oss.md's
# "Performance" section for the four fixes already applied). Same
# methodology/shape as qwen3's own
# run_qwen3_moe_profile_single_token_decode_qualification.sh. See
# remote/gpt_oss_profile_single_token_decode.sh for what actually runs
# on the pod and prints the breakdown.
#
# Usage: cloud/runpod/run_gpt_oss_profile_single_token_decode_qualification.sh [branch-or-commit] [hf-repo] [max-tokens] [cpu|gpu|both] [0|1|both]
# Defaults to this local repo's current branch, unsloth/gpt-oss-20b-BF16, 20 tokens, both, 0.
# The 5th argument (0/1/both) selects QUERN_GPT_OSS_BF16_NATIVE_GEMM's
# value for the gpu mode -- "both" runs it twice in one pod visit (old
# widen-based path, then issue #134's direct-BF16 GEMM path) and diffs
# the generated text between them, the rows=1 correctness+timing A/B
# that path's own implementation instructions asked for.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MAX_TOKENS="${3:-20}"
MODE="${4:-both}"
BF16_NATIVE="${5:-0}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/gpt-oss-profile-single-token-decode-runpod-$MODEL_TAG-$MODE-$STAMP.txt"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-100}"

echo "== Provisioning (branch under test: $BRANCH, model: $MODEL_REPO, mode: $MODE, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

# ServerAliveInterval/CountMax: without this, a silently dropped SSH
# connection leaves this foreground command hung instead of exiting --
# see run_gpt_oss_nsys_profile_qualification.sh's own comment for the
# 2027-01-02 incident that motivated adding it here too.
SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p $SSH_PORT"

echo "== Uploading remote/gpt_oss_profile_single_token_decode.sh (analyze_gpt_oss_breakdown.py comes from the branch's own git clone, done on the pod) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpt_oss_profile_single_token_decode.sh" "root@$PUBLIC_IP:~/gpt_oss_profile_single_token_decode.sh"

echo "== Running it on the pod (model download alone is ~38GB -- expect a while; the generation itself is foreground, not backgrounded, so no stdin-hang risk) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_profile_single_token_decode.sh && ~/gpt_oss_profile_single_token_decode.sh '$BRANCH' '$MODEL_REPO' '$MAX_TOKENS' '$MODE' '$BF16_NATIVE'"
REMOTE_EXIT=$?

echo "== Downloading result summary and raw per-mode JSON-trace logs ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-profile-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
for RUN_MODE in cpu gpu gpu-bf16native; do
  LOCAL_LOG="$RESULTS_DIR/gpt-oss-profile-single-token-decode-runpod-$MODEL_TAG-$RUN_MODE-$STAMP.log"
  scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
    "root@$PUBLIC_IP:~/quern-gpt-oss-profile-run-$RUN_MODE.log" "$LOCAL_LOG" 2>/dev/null || true
done

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT, raw logs saved alongside it as *-cpu-$STAMP.log / *-gpu-$STAMP.log (whichever modes ran) ==" >&2
exit "$REMOTE_EXIT"
