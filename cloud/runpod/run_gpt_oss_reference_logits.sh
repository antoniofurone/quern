#!/usr/bin/env bash
# Fills in gpt_oss.rs's `logits_match_real_transformers_reference` test
# (issue #134 / #159's pattern) with real top-8 next-token logits from
# the real Hugging Face `transformers` library -- see
# remote/gpt_oss_reference_logits.sh for what actually runs on the pod.
# Needs a large-RAM pod (gpt-oss-20b at f32 is ~84GB of weights alone),
# so this defaults GPU_ID to an H100 (2TiB system RAM observed on that
# pod type in this project's own prior runs) rather than the project's
# usual RTX 4090 default -- override GPU_ID to pick something else.
#
# Usage: cloud/runpod/run_gpt_oss_reference_logits.sh <ref> [hf-repo]
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REF="${1:?usage: run_gpt_oss_reference_logits.sh <ref> [hf-repo]}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/gpt-oss-reference-logits-$MODEL_TAG-$STAMP.txt"
LOCAL_PATCH="$REPO_ROOT/cloud/runpod/.state/gpt-oss-reference-logits-$STAMP.patch"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-150}"
export GPU_ID="${GPU_ID:-NVIDIA H100 80GB HBM3}"

echo "== Provisioning (ref=$REF, model: $MODEL_REPO, gpu: $GPU_ID, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

echo "== Uploading remote/gpt_oss_reference_logits.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpt_oss_reference_logits.sh" "root@$PUBLIC_IP:~/gpt_oss_reference_logits.sh"

# Detached launch + sentinel-file poll -- same pattern as this
# project's other gpt-oss RunPod drivers (a long-lived foreground SSH
# call has hung after the remote script finished, twice, needing a
# manual kill -9 to recover).
LAUNCHER="$(mktemp)"
cat > "$LAUNCHER" <<'LAUNCHER_EOF'
#!/usr/bin/env bash
rm -f "$HOME/gpt_oss_reference_logits.exit"
nohup bash -c 'bash "$HOME/gpt_oss_reference_logits.sh" "$@"; echo $? > "$HOME/gpt_oss_reference_logits.exit"' bash "$@" \
  > "$HOME/gpt_oss_reference_logits.stdout" 2>&1 < /dev/null &
disown
echo $!
LAUNCHER_EOF
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$LAUNCHER" "root@$PUBLIC_IP:~/gpt_oss_reference_logits_launch.sh"
rm -f "$LAUNCHER"

POLL_SECONDS="${POLL_SECONDS:-30}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-10800}"

echo "== Launching it on the pod, detached (model download, token-id extraction, torch/transformers install, reference computation) ==" >&2
REMOTE_PID="$(timeout 30 $SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_reference_logits_launch.sh && bash ~/gpt_oss_reference_logits_launch.sh '$REF' '$MODEL_REPO'")"
echo "== Running as remote PID $REMOTE_PID -- polling for its exit code every ${POLL_SECONDS}s, echoing new output as it appears ==" >&2

WAITED=0
LINES_SEEN=0
REMOTE_EXIT=""
while true; do
  NEW_OUT="$(timeout 20 $SSH "root@$PUBLIC_IP" "tail -n +$((LINES_SEEN + 1)) ~/gpt_oss_reference_logits.stdout 2>/dev/null")"
  if [ -n "$NEW_OUT" ]; then
    echo "$NEW_OUT"
    LINES_SEEN=$((LINES_SEEN + $(printf '%s\n' "$NEW_OUT" | wc -l)))
  fi
  EXIT_CODE="$(timeout 20 $SSH "root@$PUBLIC_IP" "cat ~/gpt_oss_reference_logits.exit 2>/dev/null")"
  if [ -n "$EXIT_CODE" ]; then
    REMOTE_EXIT="$EXIT_CODE"
    break
  fi
  if [ "$WAITED" -ge "$MAX_WAIT_SECONDS" ]; then
    echo "== Gave up after ${MAX_WAIT_SECONDS}s waiting for remote PID $REMOTE_PID's exit code -- see its own stdout/exit file on the pod before teardown runs ==" >&2
    REMOTE_EXIT=124
    break
  fi
  sleep "$POLL_SECONDS"
  WAITED=$((WAITED + POLL_SECONDS))
done

echo "== Downloading result summary and the patch to apply locally ==" >&2
mkdir -p "$SCRIPT_DIR/.state"
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-reflogits-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-reflogits.patch" "$LOCAL_PATCH" 2>/dev/null || true

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT, patch (if produced) saved to $LOCAL_PATCH ==" >&2
exit "$REMOTE_EXIT"
