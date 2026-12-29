#!/usr/bin/env bash
# Runs issue #134's real-weights qualification: does gpt-oss's forward
# pass (windowed + sinks attention, YaRN RoPE, fused-tensor MoE dispatch)
# actually load and run against real weight data, on both CPU and --gpu,
# not just resolve the right tensor names (already confirmed without
# downloading anything -- see docs/models/gpt-oss.md's own history,
# fetched directly from the real config.json and a BF16 mirror's
# safetensors headers)? Same overall shape as
# run_forward_pass_qualification.sh (issue #77's own CPU-vs-`--gpu`
# qualify.py battery), merged with run_qwen3_moe_check.sh's OOM-retry
# safety net (the model here is a comparable ~38GB of BF16 weights, same
# order of magnitude as the MoE checkpoint that script's own comment
# documents getting SIGKILL'd on a pod with a tighter-than-expected
# cgroup RAM limit) -- see remote/gpt_oss_check.sh for what actually
# runs on the pod.
#
# This loads a BF16 *mirror* of the official checkpoint, not
# `openai/gpt-oss-20b` itself (its official weights are MXFP4-quantized,
# which quern's loader can't decode yet -- see docs/models/gpt-oss.md).
#
# Usage: cloud/runpod/run_gpt_oss_qualification.sh [branch-or-commit] [hf-repo]
# Defaults to this local repo's current branch and unsloth/gpt-oss-20b-BF16.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/gpt-oss-check-runpod-$MODEL_TAG-$STAMP.txt"
LOCAL_QUALIFY_CPU="$RESULTS_DIR/gpt-oss-qualify-cpu-runpod-$STAMP.json"
LOCAL_QUALIFY_GPU="$RESULTS_DIR/gpt-oss-qualify-gpu-runpod-$STAMP.json"

# ~38GB of BF16 weights (sharded, 9 files -- confirmed directly from the
# real unsloth/gpt-oss-20b-BF16 model.safetensors.index.json) plus the
# build and some headroom -- between the 30GB default and the 61GB
# Qwen3-30B-A3B scripts' own 150GB, since this model is smaller than
# that one despite also being MoE.
export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-100}"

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

SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -p $SSH_PORT"

echo "== Uploading remote/gpt_oss_check.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpt_oss_check.sh" "root@$PUBLIC_IP:~/gpt_oss_check.sh"

echo "== Running it on the pod (model download alone is ~38GB, plus CPU and --gpu runs and two qualify.py batteries -- expect a long while) ==" >&2
$SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_check.sh && ~/gpt_oss_check.sh '$BRANCH' '$MODEL_REPO'"
REMOTE_EXIT=$?

echo "== Downloading result log and qualify.py reports ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result log -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-qualify-cpu.json" "$LOCAL_QUALIFY_CPU" || \
  echo "(could not download the CPU qualify.py report)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-qualify-gpu.json" "$LOCAL_QUALIFY_GPU" || \
  echo "(could not download the --gpu qualify.py report)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
