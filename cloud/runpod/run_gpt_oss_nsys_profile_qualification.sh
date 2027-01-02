#!/usr/bin/env bash
# Runs issue #134's performance follow-up, step 1 of a 3-step plan:
# Nsight Systems (`nsys`) trace of the gpt-oss `--gpu` decode path on an
# 80GB pod (same no-eviction condition as the existing
# run_gpt_oss_profile_single_token_decode_qualification.sh's own round-6
# result: moe_eviction_misses=0%), to see *why* dtoh_ns (which folds in
# real device compute, since cuBLAS dispatches async on the same stream)
# stayed the majority of measured GPU time even with zero eviction --
# real kernel compute vs. cudaMalloc/cudaFree allocation churn vs. many
# small per-call memcpys, none of which the existing atomic counters can
# tell apart. See remote/gpt_oss_nsys_profile.sh for what runs on the pod.
#
# Usage: cloud/runpod/run_gpt_oss_nsys_profile_qualification.sh [branch-or-commit] [hf-repo] [max-tokens] [0|1]
# Defaults to this local repo's current branch, unsloth/gpt-oss-20b-BF16, 40 tokens, 0.
# The 4th argument selects QUERN_GPT_OSS_BF16_NATIVE_GEMM: "1" traces
# issue #134's direct-BF16 GEMM path instead of the original widen-based
# one.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MAX_TOKENS="${3:-40}"
BF16_NATIVE="${4:-0}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/gpt-oss-nsys-profile-runpod-$MODEL_TAG-$STAMP.txt"
LOCAL_RUN_LOG="$RESULTS_DIR/gpt-oss-nsys-profile-runpod-$MODEL_TAG-$STAMP-run.log"
LOCAL_NSYS_REP="$RESULTS_DIR/gpt-oss-nsys-profile-runpod-$MODEL_TAG-$STAMP.nsys-rep"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-100}"
# Same 80GB-class pod as the no-eviction round-6 result this step is
# following up on -- see remote/gpt_oss_nsys_profile.sh's own header.
export GPU_ID="${GPU_ID:-NVIDIA H100 80GB HBM3}"

echo "== Provisioning (branch under test: $BRANCH, model: $MODEL_REPO, GPU: $GPU_ID, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

# ServerAliveInterval/CountMax (2027-01-02 incident): the first nsys
# run's plain SSH session (no keepalive) silently dropped partway
# through, without this foreground command itself ever detecting it --
# the driver's own bash process then sat hung, and killing it by hand
# triggered this script's own `trap cleanup EXIT`, tearing the pod down
# before the planned follow-up capture could run on it. A dead
# connection now gets noticed (and this command exits) within ~60s
# instead of hanging indefinitely.
SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p $SSH_PORT"

echo "== Uploading remote/gpt_oss_nsys_profile.sh (analyze_gpt_oss_breakdown.py comes from the branch's own git clone, done on the pod) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpt_oss_nsys_profile.sh" "root@$PUBLIC_IP:~/gpt_oss_nsys_profile.sh"

echo "== Running it on the pod (model download alone is ~38GB -- expect a while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_nsys_profile.sh && ~/gpt_oss_nsys_profile.sh '$BRANCH' '$MODEL_REPO' '$MAX_TOKENS' '$BF16_NATIVE'"
REMOTE_EXIT=$?

echo "== Downloading result summary, raw run log, and the .nsys-rep trace (for offline GUI inspection if ever needed) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-nsys-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-nsys-run.log" "$LOCAL_RUN_LOG" 2>/dev/null || true
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-nsys.nsys-rep" "$LOCAL_NSYS_REP" 2>/dev/null || \
  echo "(could not download the .nsys-rep trace -- non-fatal, the text stats are already in the result summary)" >&2

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
