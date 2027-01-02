#!/usr/bin/env bash
# RunPod equivalent of ../aws/provision.sh and ../gcp/provision.sh -- same
# purpose (issue #61's real-GPU correctness check), same shape, picked up
# as a third path after both hyperscalers' GPU quota defaulted to 0 on a
# new/low-usage account (see docs/benchmarks/gpu-offload-cuda.md). This
# one actually worked on the first real attempt: RunPod has no quota
# approval process at all, just prepaid credit.
#
# GPU: RTX 4090 on Secure Cloud. Picked by actually querying `runpodctl
# gpu list` on 2026-12-25, not assumed: it's the cheapest GPU with both
# "High" stock status (so it isn't the AWS/GCP capacity-exhaustion
# problem all over again) and secureCloud=true -- Community Cloud pods
# "aren't guaranteed a public IP address, so their SSH port may not be
# publicly reachable" per RunPod's own docs, which is why this doesn't
# use the cheaper Community tier despite the per-GPU-hour price being
# lower there. The pod this was developed against actually billed at
# $0.89/h (Secure Cloud's own rate, confirmed via the pod's own
# `costPerHr` field) -- noticeably more than the $0.34/h Community price
# `gpu list` shows for the same GPU, a real tradeoff, not a rounding
# difference.
set -euo pipefail

GPU_ID="${GPU_ID:-NVIDIA GeForce RTX 4090}"
IMAGE="${IMAGE:-runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404}"
CLOUD_TYPE="${CLOUD_TYPE:-SECURE}"
CONTAINER_DISK_GB="${CONTAINER_DISK_GB:-30}"
POD_NAME="${POD_NAME:-quern-gpu-test}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-10m}"
# Unset by default: RunPod's scheduler then picks any datacenter with
# stock. Set to target one explicitly when `runpodctl gpu list
# --include-unavailable` shows stock in only some datacenters (confirmed
# 2027-01-02: Secure Cloud RTX 4090 showed "Low" stock in EUR-IS-1 and no
# stock anywhere else, while unscoped `pod create` calls kept failing
# with "no longer any instances available" -- consistent with the
# scheduler trying zero-stock datacenters instead of the one with stock).
DATA_CENTER_IDS="${DATA_CENTER_IDS:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="$SCRIPT_DIR/.state"
KEYS_DIR="$SCRIPT_DIR/.keys"
mkdir -p "$STATE_DIR" "$KEYS_DIR"
chmod 700 "$KEYS_DIR"
STATE_FILE="$STATE_DIR/instance.env"

if [[ -f "$STATE_FILE" ]]; then
  echo "A tracked pod already exists ($STATE_FILE) -- run teardown.sh first, or inspect/remove that file if it's stale." >&2
  exit 1
fi

if ! command -v runpodctl >/dev/null 2>&1; then
  echo "runpodctl not found -- install it first: curl -fsSL https://cli.runpod.net | sudo bash" >&2
  exit 1
fi
if ! runpodctl pod list >/dev/null 2>&1; then
  echo "runpodctl isn't authenticated -- run: runpodctl config --apiKey YOUR_KEY (get one from the RunPod console, Settings > API Keys)" >&2
  exit 1
fi

KEY_NAME="quern-gpu-test"
KEY_FILE="$KEYS_DIR/$KEY_NAME"
if [[ ! -f "$KEY_FILE" ]]; then
  echo "Generating a dedicated SSH keypair for these runs: $KEY_FILE" >&2
  ssh-keygen -t ed25519 -f "$KEY_FILE" -N "" -C "$KEY_NAME" -q
fi
# RunPod has no per-pod key argument on `pod create` -- keys are account-
# level (injected into every new pod automatically, confirmed: a pod
# created while this key was already registered had it in its PUBLIC_KEY
# env alongside the account's pre-existing key). Idempotent: "added":
# true/false either way, never errors on a duplicate.
runpodctl ssh add-key --key-file "${KEY_FILE}.pub" >/dev/null
echo "SSH key registered with the RunPod account: $KEY_NAME" >&2

echo "== Creating pod: GPU=$GPU_ID, image=$IMAGE, cloud=$CLOUD_TYPE, data_center=${DATA_CENTER_IDS:-any} ==" >&2
# `set -e` would otherwise exit this script on a failing `pod create`
# *before* the `echo` below ever ran -- a real pod-create error (e.g. a
# transient "no instances available" capacity blip, hit for real during
# issue #140's qualification run) was silently swallowed this way,
# printing nothing past the line above. Disabled around just this one
# command so its output always gets printed, success or failure, then
# checked explicitly.
set +e
DATA_CENTER_ARGS=()
if [[ -n "$DATA_CENTER_IDS" ]]; then
  DATA_CENTER_ARGS=(--data-center-ids "$DATA_CENTER_IDS")
fi
CREATE_OUTPUT=$(runpodctl pod create \
  --name "$POD_NAME" \
  --gpu-id "$GPU_ID" \
  --image "$IMAGE" \
  --cloud-type "$CLOUD_TYPE" \
  --ports "22/tcp" \
  --container-disk-in-gb "$CONTAINER_DISK_GB" \
  "${DATA_CENTER_ARGS[@]}" \
  --wait --wait-for ssh --wait-timeout "$WAIT_TIMEOUT" 2>&1)
CREATE_STATUS=$?
set -e
echo "$CREATE_OUTPUT" >&2
if [[ $CREATE_STATUS -ne 0 ]]; then
  echo "runpodctl pod create failed (exit $CREATE_STATUS) -- see its output above for the real error (e.g. retry on a transient capacity error)." >&2
  exit 1
fi

# `pod create`'s own stdout mixes human progress lines ("waiting for
# ssh on pod ...") with a final JSON object -- extracted by finding the
# first '{' rather than relying on stream separation, which wasn't
# verified to be stdout-vs-stderr-clean.
POD_JSON=$(echo "$CREATE_OUTPUT" | python3 -c "
import sys
text = sys.stdin.read()
start = text.index('{')
print(text[start:])
" 2>/dev/null) || {
  echo "Couldn't find a JSON object in pod create's output -- check the output above for the actual error." >&2
  exit 1
}

POD_ID=$(echo "$POD_JSON" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")
PUBLIC_IP=$(echo "$POD_JSON" | python3 -c "import json,sys; print(json.load(sys.stdin)['ssh']['ip'])")
SSH_PORT=$(echo "$POD_JSON" | python3 -c "import json,sys; print(json.load(sys.stdin)['ssh']['port'])")
COST_PER_HR=$(echo "$POD_JSON" | python3 -c "import json,sys; print(json.load(sys.stdin).get('costPerHr', '?'))")

cat > "$STATE_FILE" <<EOF
POD_ID=$POD_ID
PUBLIC_IP=$PUBLIC_IP
SSH_PORT=$SSH_PORT
KEY_FILE=$KEY_FILE
EOF

echo "== Pod running ==" >&2
echo "  Pod ID:      $POD_ID" >&2
echo "  SSH:         ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -p $SSH_PORT root@$PUBLIC_IP" >&2
echo "  Cost/hour:   \$$COST_PER_HR" >&2
echo "State saved to: $STATE_FILE (teardown.sh reads it)" >&2
