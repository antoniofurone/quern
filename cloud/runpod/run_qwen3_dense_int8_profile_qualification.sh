#!/usr/bin/env bash
# Runs issue #118's int8-vs-BF16 diagnostic session: two full
# generations (BF16 default, then --quantize) against a small dense
# Qwen3 checkpoint, both with RUST_LOG=debug, so the GPU weight
# cache's own hit/miss/timing counters (gpu_cache_stats/
# gpu_timing_stats, logged today only by qwen3.rs's "forward_batch
# breakdown" line) show directly whether --quantize is missing the GPU
# cache on (near) every call, or hitting it and still paying some
# other per-call cost -- neither the cache-sharing fix nor removing
# the widening kernel's per-element division closed the measured
# ~3.3-3.6x decode slowdown on Qwen2.5-0.5B/Llama-3.1-8B-Instruct, so
# this is the next "stop guessing, measure it" step rather than a
# second shot at the same fix. See
# remote/gpu_int8_profile_qwen3_dense.sh for what actually runs on the
# pod.
#
# Usage: cloud/runpod/run_qwen3_dense_int8_profile_qualification.sh [branch-or-commit] [hf-repo] [max-tokens]
# Defaults to this local repo's current branch, Qwen/Qwen3-0.6B and 20 tokens.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-Qwen/Qwen3-0.6B}"
MAX_TOKENS="${3:-20}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/gpu-int8-profile-qwen3-dense-runpod-$MODEL_TAG-$STAMP.txt"

echo "== Provisioning (branch under test: $BRANCH, model: $MODEL_REPO) ==" >&2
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

echo "== Uploading remote/gpu_int8_profile_qwen3_dense.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpu_int8_profile_qwen3_dense.sh" "root@$PUBLIC_IP:~/gpu_int8_profile_qwen3_dense.sh"

echo "== Running it on the pod (small model, two full generations -- expect a few minutes) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpu_int8_profile_qwen3_dense.sh && ~/gpu_int8_profile_qwen3_dense.sh '$BRANCH' '$MODEL_REPO' '$MAX_TOKENS'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-int8-profile-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
