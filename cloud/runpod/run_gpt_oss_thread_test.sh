#!/usr/bin/env bash
# Same-pod thread-count test for issue #134's gpt-oss CPU decode path,
# after the direct-BF16-kernel fix: expert time is now almost entirely
# parallel matmul (the conversion cost the kernel removed), so more
# rayon threads might help further. One pod, one build, one model
# download, six runs at --threads 4/8/16 (each repeated, alternating
# order) -- see remote/gpt_oss_thread_test.sh for what actually runs.
#
# Usage: cloud/runpod/run_gpt_oss_thread_test.sh <ref> [hf-repo] [max-tokens]
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REF="${1:?usage: run_gpt_oss_thread_test.sh <ref> [hf-repo] [max-tokens]}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MAX_TOKENS="${3:-20}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MODEL_TAG="$(basename "$MODEL_REPO")"
LOCAL_RESULT="$RESULTS_DIR/gpt-oss-thread-test-$MODEL_TAG-$STAMP.txt"

export CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-100}"

echo "== Provisioning (ref=$REF, model: $MODEL_REPO, container disk: ${CONTAINER_DISK_GB}GB) ==" >&2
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

echo "== Uploading remote/gpt_oss_thread_test.sh ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$SCRIPT_DIR/remote/gpt_oss_thread_test.sh" "root@$PUBLIC_IP:~/gpt_oss_thread_test.sh"

# Detached launch + sentinel-file poll -- same pattern (and same reason)
# as run_gpt_oss_cache_ab_test.sh: a long-lived foreground SSH call has
# hung twice after the remote script had already finished, needing a
# manual kill -9 to recover. Polling a file sidesteps the whole bug
# class regardless of its root cause.
LAUNCHER="$(mktemp)"
cat > "$LAUNCHER" <<'LAUNCHER_EOF'
#!/usr/bin/env bash
rm -f "$HOME/gpt_oss_thread_test.exit"
nohup bash -c 'bash "$HOME/gpt_oss_thread_test.sh" "$@"; echo $? > "$HOME/gpt_oss_thread_test.exit"' bash "$@" \
  > "$HOME/gpt_oss_thread_test.stdout" 2>&1 < /dev/null &
disown
echo $!
LAUNCHER_EOF
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$LAUNCHER" "root@$PUBLIC_IP:~/gpt_oss_thread_test_launch.sh"
rm -f "$LAUNCHER"

POLL_SECONDS="${POLL_SECONDS:-30}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-10800}"

echo "== Launching it on the pod, detached (one model download, one build, six generations) ==" >&2
REMOTE_PID="$(timeout 30 $SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_thread_test_launch.sh && bash ~/gpt_oss_thread_test_launch.sh '$REF' '$MODEL_REPO' '$MAX_TOKENS'")"
echo "== Running as remote PID $REMOTE_PID -- polling for its exit code every ${POLL_SECONDS}s, echoing new output as it appears ==" >&2

WAITED=0
LINES_SEEN=0
REMOTE_EXIT=""
while true; do
  NEW_OUT="$(timeout 20 $SSH "root@$PUBLIC_IP" "tail -n +$((LINES_SEEN + 1)) ~/gpt_oss_thread_test.stdout 2>/dev/null")"
  if [ -n "$NEW_OUT" ]; then
    echo "$NEW_OUT"
    LINES_SEEN=$((LINES_SEEN + $(printf '%s\n' "$NEW_OUT" | wc -l)))
  fi
  EXIT_CODE="$(timeout 20 $SSH "root@$PUBLIC_IP" "cat ~/gpt_oss_thread_test.exit 2>/dev/null")"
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

echo "== Downloading result summary and the six raw per-run JSON-trace logs ==" >&2
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "root@$PUBLIC_IP:~/quern-gpt-oss-thread-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result summary -- check with: ssh -i $KEY_FILE -p $SSH_PORT root@$PUBLIC_IP, before teardown runs)" >&2
for LABEL in t4_1 t8_1 t16_1 t16_2 t8_2 t4_2; do
  LOCAL_LOG="$RESULTS_DIR/gpt-oss-thread-test-$MODEL_TAG-$LABEL-$STAMP.log"
  scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
    "root@$PUBLIC_IP:~/quern-gpt-oss-thread-$LABEL.log" "$LOCAL_LOG" 2>/dev/null || true
done

echo "== Done: exit=$REMOTE_EXIT, result saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
