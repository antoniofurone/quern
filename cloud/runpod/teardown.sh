#!/usr/bin/env bash
# RunPod equivalent of ../aws/teardown.sh and ../gcp/teardown.sh. Reads
# cloud/runpod/.state/instance.env (written by provision.sh) and deletes
# the pod it describes. Always run after a qualification run, success or
# failure -- this pod bills by the hour whether or not anyone is using it.
#
# Pass --full to also remove the dedicated SSH key from the RunPod
# account (skipped by default so the next run doesn't need to recreate
# and re-register it).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="$SCRIPT_DIR/.state/instance.env"
FULL=0
[[ "${1:-}" == "--full" ]] && FULL=1

if [[ ! -f "$STATE_FILE" ]]; then
  echo "No tracked pod at $STATE_FILE -- nothing to do." >&2
  exit 0
fi
# shellcheck source=/dev/null
source "$STATE_FILE"

echo "Deleting pod $POD_ID..." >&2
runpodctl pod delete "$POD_ID"
echo "Pod deleted." >&2

if [[ "$FULL" == "1" ]]; then
  echo "Removing the dedicated SSH key from the RunPod account (--full)..." >&2
  runpodctl ssh remove-key --name quern-gpu-test || \
    echo "  (key removal failed -- check 'runpodctl ssh list-keys' manually)" >&2
  rm -f "$KEY_FILE" "${KEY_FILE}.pub"
fi

rm -f "$STATE_FILE"
echo "Done." >&2
