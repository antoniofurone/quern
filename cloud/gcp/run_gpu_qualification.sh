#!/usr/bin/env bash
# GCP equivalent of ../aws/run_gpu_qualification.sh. Provisions, waits for
# SSH, runs remote/gpu_matmul_check.sh on the instance, downloads the
# result, and *always* tears the instance down on the way out (success,
# test failure, or this script crashing partway through) via the EXIT
# trap below. Prefer this over calling provision.sh/teardown.sh by hand.
#
# Usage: cloud/gcp/run_gpu_qualification.sh [branch-or-commit]
# Defaults to this local repo's current branch.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BRANCH="${1:-$(cd "$REPO_ROOT" && git rev-parse --abbrev-ref HEAD)}"
RESULTS_DIR="$REPO_ROOT/docs/benchmarks/raw"
mkdir -p "$RESULTS_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_RESULT="$RESULTS_DIR/gpu-matmul-check-gcp-$STAMP.txt"

echo "== Provisioning (branch under test: $BRANCH) ==" >&2
set -e
"$SCRIPT_DIR/provision.sh"
set +e

# shellcheck source=/dev/null
source "$SCRIPT_DIR/.state/instance.env"

cleanup() {
  echo "== Tearing down instance $INSTANCE_NAME (always runs, see this script's own comment) ==" >&2
  "$SCRIPT_DIR/teardown.sh"
}
trap cleanup EXIT

SSH_CMD=(gcloud compute ssh "$INSTANCE_NAME" --project "$PROJECT" --zone "$ZONE" --command)
echo "== Waiting for SSH on $PUBLIC_IP ==" >&2
for _ in $(seq 1 30); do
  if "${SSH_CMD[@]}" true 2>/dev/null; then
    break
  fi
  sleep 10
done
if ! "${SSH_CMD[@]}" true 2>/dev/null; then
  echo "SSH never came up after 5 minutes -- giving up (instance will still be torn down)." >&2
  exit 1
fi

echo "== Uploading remote/gpu_matmul_check.sh ==" >&2
gcloud compute scp --project "$PROJECT" --zone "$ZONE" --quiet \
  "$SCRIPT_DIR/remote/gpu_matmul_check.sh" "$INSTANCE_NAME:~/gpu_matmul_check.sh"

echo "== Running it on the instance (this is the part that takes a few minutes: cuBLAS check, Rust toolchain install, then the actual build+test) ==" >&2
"${SSH_CMD[@]}" "chmod +x ~/gpu_matmul_check.sh && ~/gpu_matmul_check.sh '$BRANCH'"
REMOTE_EXIT=$?

echo "== Downloading result log ==" >&2
gcloud compute scp --project "$PROJECT" --zone "$ZONE" --quiet \
  "$INSTANCE_NAME:~/quern-gpu-qualify-result.txt" "$LOCAL_RESULT" || \
  echo "(could not download the result file -- check with: gcloud compute ssh $INSTANCE_NAME --project $PROJECT --zone $ZONE, before teardown runs)" >&2

echo "== Done: exit=$REMOTE_EXIT, log saved to $LOCAL_RESULT ==" >&2
exit "$REMOTE_EXIT"
