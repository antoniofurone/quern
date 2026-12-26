#!/usr/bin/env bash
# Runs issue #84's VRAM-risk check: does GpuMatmul's unconditional
# weight cache actually threaten the pod's GPU VRAM against
# Qwen3-30B-A3B's MoE experts (src/gpu.rs's own module doc comment
# flags this as a real, untested risk), and if it does, does the
# existing per-call Err-on-alloc-failure -> CPU-fallback path save the
# run gracefully? See docs/benchmarks/gpu-weight-cache.md for the
# question this answers and remote/qwen3_moe_gpu_vram_check.sh for
# what actually runs on the pod. Same provision/teardown shape as
# run_qwen3_moe_gpu_qualification.sh -- a separate script (not a flag
# on that one) because this one also downloads and tees back a GPU
# memory time series, which that one has no reason to carry.
#
# Usage: cloud/runpod/run_qwen3_moe_gpu_vram_qualification.sh [branch-or-commit] [hf-repo]
# Defaults to this local repo's current branch and Qwen/Qwen3-30B-A3B.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/qwen3-moe-gpu-vram-check-runpod-$MODEL_TAG-$STAMP.txt"
LOCAL_MEMLOG="$RESULTS_DIR/qwen3-moe-gpu-vram-memlog-runpod-$MODEL_TAG-$STAMP.csv"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-150}"

echo "== Provisioning (branch under test: $BRANCH, model: $MODEL_REPO, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

# ServerAlive* on top of every other script's own SSH options here: this
# one starts a background process on the remote end (the GPU memory
# sampler, see remote/qwen3_moe_gpu_vram_check.sh's own comment on a real
# stderr-fd bug that caused this exact session to hang for ~15 minutes
# past the remote script's actual completion, 2026-12-26) -- redirecting
# that process's fds fixes the known cause, but a keepalive is cheap
# insurance against *any* silently-stale connection (a real possibility
# independent of that fix) rather than relying on a human noticing and
# killing the hung ssh process by hand, which is what actually happened
# that first time.
SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p $SSH_PORT"

echo "== Uploading remote/qwen3_moe_gpu_vram_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/qwen3_moe_gpu_vram_check.sh" "root@$PUBLIC_IP:~/qwen3_moe_gpu_vram_check.sh"

echo "== Running it on the pod (model download + release build + a 200-token --gpu generation while sampling nvidia-smi -- expect a while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/qwen3_moe_gpu_vram_check.sh && ~/qwen3_moe_gpu_vram_check.sh '$BRANCH' '$MODEL_REPO'"
REMOTE_EXIT=$?

echo "== Downloading result log and GPU memory time series ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-qwen3-moe-gpu-vram-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-qwen3-moe-gpu-vram-memlog.csv" "$LOCAL_MEMLOG" || \
  echo "(could not download the GPU memory time series)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT, memlog saved to $LOCAL_MEMLOG ==" >&2
exit "$REMOTE_EXIT"
