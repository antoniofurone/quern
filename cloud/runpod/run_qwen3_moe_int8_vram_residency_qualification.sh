#!/usr/bin/env bash
# The "fondamentale" test: does int8's smaller GPU-cache footprint let
# more of Qwen3-30B-A3B's MoE experts stay resident under VRAM
# pressure (fewer cache misses) than BF16, on real hardware -- #118's
# own original motivating promise, see
# remote/qwen3_moe_int8_vram_residency_check.sh's own header comment
# for why that script's default --max-vram-pct sits between int8's
# and BF16's footprint for this model, and why an 80GB A100 (not the
# RTX 4090 every other script here defaults to, since RunPod doesn't
# guarantee that name's VRAM -- moe-batched-native-bf16-gemm.md saw
# ~25GB and ~50GB for the same "RTX 4090" gpu-id) is this script's own
# default, for a known, stable VRAM amount to size the pct against.
#
# Usage: cloud/runpod/run_qwen3_moe_int8_vram_residency_qualification.sh [branch-or-commit] [hf-repo] [max-tokens] [vram-pct]
# Defaults to this local repo's current branch, Qwen/Qwen3-30B-A3B, 60 tokens, 50%.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-Qwen/Qwen3-30B-A3B}"
MAX_TOKENS="${3:-60}"
VRAM_PCT="${4:-50}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/qwen3-moe-int8-vram-residency-runpod-$MODEL_TAG-$STAMP.txt"
LOCAL_BF16_LOG="$RESULTS_DIR/qwen3-moe-int8-vram-residency-runpod-$MODEL_TAG-$STAMP-bf16.log"
LOCAL_QUANT_LOG="$RESULTS_DIR/qwen3-moe-int8-vram-residency-runpod-$MODEL_TAG-$STAMP-quant.log"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-150}"
export GPU_ID="${GPU_ID:-NVIDIA A100 80GB PCIe}"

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

SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p $SSH_PORT"

echo "== Uploading remote/qwen3_moe_int8_vram_residency_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/qwen3_moe_int8_vram_residency_check.sh" "root@$PUBLIC_IP:~/qwen3_moe_int8_vram_residency_check.sh"

# No need to separately upload remote/analyze_breakdown.py: it's already
# tracked in the repo at that same path, so the remote script's own `git
# clone` brings it in. A prior version of this script pre-created
# ~/quern/cloud/runpod/remote via `mkdir -p` to scp it there ahead of
# time -- that left a non-empty ~/quern behind, which made `git clone`
# fail outright (confirmed on a real pod, 2026-12-27).
echo "== Running it on the pod (model download alone is ~61GB -- expect a while; two full generations back to back, BF16 then --quantize) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/qwen3_moe_int8_vram_residency_check.sh && ~/qwen3_moe_int8_vram_residency_check.sh '$BRANCH' '$MODEL_REPO' '$MAX_TOKENS' '$VRAM_PCT'"
REMOTE_EXIT=$?

echo "== Downloading result summary and both raw JSON-trace logs ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-moe-int8-vram-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-moe-int8-vram-bf16.log" "$LOCAL_BF16_LOG" || \
  echo "(could not download the BF16 raw trace log)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-moe-int8-vram-quant.log" "$LOCAL_QUANT_LOG" || \
  echo "(could not download the --quantize raw trace log)" >&2

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT, raw logs saved to $LOCAL_BF16_LOG / $LOCAL_QUANT_LOG ==" >&2
exit "$REMOTE_EXIT"
