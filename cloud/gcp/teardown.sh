#!/usr/bin/env bash
# GCP equivalent of ../aws/teardown.sh. Reads cloud/gcp/.state/instance.env
# (written by provision.sh) and deletes the instance it describes. Always
# run after a qualification run, success or failure -- this instance
# bills by the hour whether or not anyone is using it.
#
# Pass --full to also remove the firewall rule created for it (skipped
# by default so the next run doesn't need to recreate it -- only the
# hourly instance itself is torn down by default).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="$SCRIPT_DIR/.state/instance.env"
FULL=0
[[ "${1:-}" == "--full" ]] && FULL=1

if [[ ! -f "$STATE_FILE" ]]; then
  echo "No tracked instance at $STATE_FILE -- nothing to do." >&2
  exit 0
fi
# shellcheck source=/dev/null
source "$STATE_FILE"

echo "Deleting instance $INSTANCE_NAME in $ZONE..." >&2
gcloud compute instances delete "$INSTANCE_NAME" --project "$PROJECT" --zone "$ZONE" --quiet
echo "Instance deleted." >&2

if [[ "$FULL" == "1" ]]; then
  echo "Removing firewall rule $FIREWALL_RULE_NAME (--full)..." >&2
  gcloud compute firewall-rules delete "$FIREWALL_RULE_NAME" --project "$PROJECT" --quiet || \
    echo "  (firewall rule delete failed -- check manually)" >&2
fi

rm -f "$STATE_FILE"
echo "Done." >&2
