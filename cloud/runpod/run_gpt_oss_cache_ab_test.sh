#!/usr/bin/env bash
# Same-pod A/B test for issue #134's CPU-side expert-row cache
# (GptOssModel::expert_row_cache): the cross-pod comparison this test
# replaces couldn't be trusted (pod-to-pod variance swamped the
# tok/s signal, a real review point). This provisions exactly one pod,
# downloads the model once, builds the commit right before the cache
# was added and the current HEAD with it, and runs both back-to-back
# (then reversed) with identical prompt/seed/temp/threads/--max-ram-pct
# -- see remote/gpt_oss_cache_ab_test.sh for what actually runs on the
# pod.
#
# Usage: cloud/runpod/run_gpt_oss_cache_ab_test.sh <before-ref> <after-ref> [hf-repo] [max-tokens]
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BEFORE_REF="${1:?usage: run_gpt_oss_cache_ab_test.sh <before-ref> <after-ref> [hf-repo] [max-tokens]}"
AFTER_REF="${2:?usage: run_gpt_oss_cache_ab_test.sh <before-ref> <after-ref> [hf-repo] [max-tokens]}"
MODEL_REPO="${3:-unsloth/gpt-oss-20b-BF16}"
MAX_TOKENS="${4:-20}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/gpt-oss-cache-ab-test-$MODEL_TAG-$STAMP.txt"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-100}"

echo "== Provisioning (before=$BEFORE_REF, after=$AFTER_REF, model: $MODEL_REPO, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
set -e
"$SCRIPT_DIR/provision.sh"
set +e

# shellcheck source=/dev/null
source "$SCRIPT_DIR/.state/instance.env"

cleanup() {
  echo "== Tearing down pod $POD_ID (always runs) ==" >&2
  "$SCRIPT_DIR/teardown.sh"
}
trap cleanup EXIT

SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -p $SSH_PORT"

echo "== Uploading remote/gpt_oss_cache_ab_test.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpt_oss_cache_ab_test.sh" "root@$PUBLIC_IP:~/gpt_oss_cache_ab_test.sh"

echo "== Running it on the pod (one model download, two builds, four generations -- expect a while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_cache_ab_test.sh && ~/gpt_oss_cache_ab_test.sh '$BEFORE_REF' '$AFTER_REF' '$MODEL_REPO' '$MAX_TOKENS'"
REMOTE_EXIT=$?

echo "== Downloading result summary and the four raw per-run JSON-trace logs ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-ab-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
for LABEL in before_1 after_1 after_2 before_2; do
  LOCAL_LOG="$RESULTS_DIR/gpt-oss-cache-ab-test-$MODEL_TAG-$LABEL-$STAMP.log"
  scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
    "root@$PUBLIC_IP:~/quern-gpt-oss-ab-$LABEL.log" "$LOCAL_LOG" 2>/dev/null || true
done

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
