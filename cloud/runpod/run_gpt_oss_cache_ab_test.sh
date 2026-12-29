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

# Launches the remote script detached (nohup'd, stdin/stdout/stderr all
# redirected away from this SSH session's own channel) instead of
# blocking this script's single long-lived SSH call on it, as an
# earlier version of this script did: twice in practice, that call
# never returned even after the remote script had already finished and
# written its own "RESULT_MARKER exit=0" line -- something on the pod
# (never pinned down; not this script's own doing, since it redirects
# every long step's stdin/stdout/stderr already) held the channel's
# underlying pipe open, so the local `ssh` process just sat there
# forever waiting for EOF that was never coming, needing a manual
# `kill -9` on the stuck local `ssh` PID to recover -- exactly the
# "require manual intervention" this rewrite removes. Polling a sentinel
# file for the remote exit code, instead of relying on the SSH
# channel's own close, sidesteps the whole class of bug regardless of
# its root cause: nothing here depends on the channel ever closing
# cleanly.
LAUNCHER="$(mktemp)"
cat > "$LAUNCHER" <<'LAUNCHER_EOF'
#!/usr/bin/env bash
rm -f "$HOME/gpt_oss_cache_ab_test.exit"
nohup bash -c 'bash "$HOME/gpt_oss_cache_ab_test.sh" "$@"; echo $? > "$HOME/gpt_oss_cache_ab_test.exit"' bash "$@" \
  > "$HOME/gpt_oss_cache_ab_test.stdout" 2>&1 < /dev/null &
disown
echo $!
LAUNCHER_EOF
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  "$LAUNCHER" "root@$PUBLIC_IP:~/gpt_oss_cache_ab_test_launch.sh"
rm -f "$LAUNCHER"

POLL_SECONDS="${POLL_SECONDS:-30}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-10800}"  # 3h: this test alone has taken 20-40 min; a genuine hang still gets caught, not waited on forever

# Every SSH call below -- the launch itself included -- is wrapped in
# `timeout`: each one is individually meant to return almost instantly
# (launching a detached background job, or reading one small file), so
# none of them legitimately needs more than a few seconds; one of
# *these* calls hanging the same way the old single long-lived one did
# would just reintroduce the exact problem this rewrite exists to
# remove, so each gets its own hard ceiling rather than trusting the
# channel to close on its own.
echo "== Launching it on the pod, detached (one model download, two builds, four generations -- expect a while) ==" >&2
REMOTE_PID="$(timeout 30 $SSH "root@$PUBLIC_IP" "chmod +x ~/gpt_oss_cache_ab_test_launch.sh && bash ~/gpt_oss_cache_ab_test_launch.sh '$BEFORE_REF' '$AFTER_REF' '$MODEL_REPO' '$MAX_TOKENS'")"
echo "== Running as remote PID $REMOTE_PID -- polling for its exit code every ${POLL_SECONDS}s, echoing new output as it appears ==" >&2

WAITED=0
LINES_SEEN=0
REMOTE_EXIT=""
while true; do
  NEW_OUT="$(timeout 20 $SSH "root@$PUBLIC_IP" "tail -n +$((LINES_SEEN + 1)) ~/gpt_oss_cache_ab_test.stdout 2>/dev/null")"
  if [ -n "$NEW_OUT" ]; then
    echo "$NEW_OUT"
    LINES_SEEN=$((LINES_SEEN + $(printf '%s\n' "$NEW_OUT" | wc -l)))
  fi
  EXIT_CODE="$(timeout 20 $SSH "root@$PUBLIC_IP" "cat ~/gpt_oss_cache_ab_test.exit 2>/dev/null")"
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
