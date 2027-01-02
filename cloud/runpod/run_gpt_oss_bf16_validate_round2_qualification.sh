#!/usr/bin/env bash
# Runs issue #134's BF16-native GEMM path validation, round 2: logit-
# level correctness across several prompts (point 1 of the agreed
# plan) plus an alternating-order timing A/B and a per-path nsys trace
# on a longer generation (point 2), all in one pod session. See
# remote/gpt_oss_bf16_validate_round2.sh for what actually runs on the
# pod.
#
# Usage: cloud/runpod/run_gpt_oss_bf16_validate_round2_qualification.sh [branch-or-commit] [hf-repo]
# Defaults to this local repo's current branch, unsloth/gpt-oss-20b-BF16.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/gpt-oss-bf16-validate2-runpod-$MODEL_TAG-$STAMP.txt"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-100}"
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

# ServerAliveInterval/CountMax: see run_gpt_oss_nsys_profile_qualification.sh's
# own comment for the 2027-01-02 incident (a silently dropped SSH
# session, with no keepalive, left a hung driver process whose own
# `trap cleanup EXIT` tore a still-needed pod down once killed by hand).
SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p $SSH_PORT"

echo "== Uploading remote/gpt_oss_bf16_validate_round2.sh (analyze_*.py comes from the branch's own git clone, done on the pod) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpt_oss_bf16_validate_round2.sh" "root@$PUBLIC_IP:~/gpt_oss_bf16_validate_round2.sh"

echo "== Running it on the pod (model download alone is ~38GB -- expect a while; 4 prompts x 2 paths for correctness, 4 timing runs, 2 nsys traces) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_bf16_validate_round2.sh && ~/gpt_oss_bf16_validate_round2.sh '$BRANCH' '$MODEL_REPO'"
REMOTE_EXIT=$?

echo "== Downloading result summary (everything readable is in this one file) ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-bf16-validate2-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Downloading the 4 timing JSON logs (for a later deeper look, if the summary's own breakdown isn't enough) ==" >&2
RUN_ORDER=(old-0 new-1 new-2 old-3)
for tag in "${RUN_ORDER[@]}"; do
  scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
    "root@$PUBLIC_IP:~/quern-timing-$tag.log" "$RESULTS_DIR/gpt-oss-bf16-validate2-timing-$tag-$STAMP.log" 2>/dev/null || true
done

echo "== Downloading the 2 nsys run logs (plain text; the .nsys-rep traces are deliberately NOT downloaded -- see feedback_nsys_rep_secret_leak: they embed the full process env, which can include a live API key, so they never get git-added) ==" >&2
for variant in old new; do
  scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
    "root@$PUBLIC_IP:~/quern-gpt-oss-nsys2-$variant-run.log" "$RESULTS_DIR/gpt-oss-bf16-validate2-nsys-$variant-run-$STAMP.log" 2>/dev/null || true
done

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
