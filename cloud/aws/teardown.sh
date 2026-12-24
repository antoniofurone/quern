#!/usr/bin/env bash
# Terminates the instance provision.sh launched (reads cloud/aws/.state/instance.env,
# written by provision.sh -- nothing to pass on the command line for the
# common case). Always run after a qualification run, success or failure:
# this instance bills by the hour whether or not anyone is using it.
#
# Pass --full to also remove the security group and key pair (skipped by
# default so a security group with the right SSH rule, and a usable key
# pair, don't both need recreating for the *next* run -- only the hourly
# instance itself is torn down by default).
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

echo "Terminating instance $INSTANCE_ID in $REGION..." >&2
aws ec2 terminate-instances --region "$REGION" --instance-ids "$INSTANCE_ID" >/dev/null
aws ec2 wait instance-terminated --region "$REGION" --instance-ids "$INSTANCE_ID"
echo "Instance terminated." >&2

if [[ "$FULL" == "1" ]]; then
  echo "Removing security group $SG_ID and key pair $KEY_NAME (--full)..." >&2
  aws ec2 delete-security-group --region "$REGION" --group-id "$SG_ID" >/dev/null || \
    echo "  (security group delete failed -- it may still be attached to something; check manually)" >&2
  aws ec2 delete-key-pair --region "$REGION" --key-name "$KEY_NAME" >/dev/null || true
  rm -f "$KEY_FILE"
fi

rm -f "$STATE_FILE"
echo "Done." >&2
