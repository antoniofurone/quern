#!/usr/bin/env bash
# GCP equivalent of ../aws/provision.sh -- same purpose, same "one
# instance, scripted, always torn down again" shape, same reason it
# exists (issue #61's real-GPU correctness check, unverifiable on this
# project's own no-GPU dev machine). See that file's own comment for the
# full rationale; only the provider-specific details differ below.
#
# Region: europe-west1 (Belgium). Checked via the Cloud Billing Catalog
# API on 2026-12-24, not assumed: among the EU regions that actually
# offer a T4 GPU (europe-west1/west2/west3/west4/central2), this one priced
# cheapest -- on-demand T4 at $0.35/h (vs $0.41 in Warsaw/London/Frankfurt),
# n1-standard-4 (4 vCPU + 15GB RAM, matching AWS's g4dn.xlarge shape) at
# ~$0.209/h in the same region -- about $0.56/h all in, on par with the
# $0.558/h found for AWS's eu-north-1. Re-run the lookup in this file's
# README if this is picked up again much later.
#
# Instance: n1-standard-4 + 1x nvidia-tesla-t4. As with the AWS script,
# this is sized for "verify the matmul kernel's math on *some* real CUDA
# device," not a throughput benchmark -- the cheapest real GPU shape
# available, not a bigger one "to be safe."
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
if [[ -z "$PROJECT" ]]; then
  echo "No GCP project configured (gcloud config get-value project returned nothing) -- run 'gcloud config set project <id>' first." >&2
  exit 1
fi
ZONE="${ZONE:-europe-west1-b}"
REGION="${REGION:-${ZONE%-*}}"
MACHINE_TYPE="${MACHINE_TYPE:-n1-standard-4}"
ACCELERATOR="${ACCELERATOR:-type=nvidia-tesla-t4,count=1}"
# Looked up fresh (see this script's own instructions for the exact
# command), not hardcoded by version: Google rebuilds this family
# regularly, and the "common-cu*" naming's CUDA version suffix changes
# with it -- a stale hardcoded image name would silently stop existing.
IMAGE_FAMILY="${IMAGE_FAMILY:-}"
IMAGE_PROJECT="deeplearning-platform-release"
INSTANCE_NAME="${INSTANCE_NAME:-quern-gpu-test}"
FIREWALL_RULE_NAME="${FIREWALL_RULE_NAME:-quern-gpu-test-ssh}"
NETWORK_TAG="quern-gpu-test"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="$SCRIPT_DIR/.state"
mkdir -p "$STATE_DIR"
STATE_FILE="$STATE_DIR/instance.env"

if [[ -f "$STATE_FILE" ]]; then
  echo "A tracked instance already exists ($STATE_FILE) -- run teardown.sh first, or inspect/remove that file if it's stale." >&2
  exit 1
fi

echo "== Project: $PROJECT, zone: $ZONE, machine type: $MACHINE_TYPE ==" >&2

if [[ -z "$IMAGE_FAMILY" ]]; then
  IMAGE_FAMILY=$(gcloud compute images list --project "$IMAGE_PROJECT" \
    --filter="family~'^common-cu.*-ubuntu-2204-nvidia'" \
    --format="value(family)" --sort-by="~creationTimestamp" --limit=1)
fi
if [[ -z "$IMAGE_FAMILY" ]]; then
  echo "No matching Deep Learning VM image family found under project $IMAGE_PROJECT." >&2
  exit 1
fi
echo "Image family: $IMAGE_FAMILY (project: $IMAGE_PROJECT)" >&2

MY_IP=$(curl -s https://checkip.amazonaws.com)
if [[ -z "$MY_IP" ]]; then
  echo "Couldn't determine this machine's public IP (needed to scope the SSH firewall rule)." >&2
  exit 1
fi
echo "Caller IP for SSH ingress: ${MY_IP}/32" >&2

if gcloud compute firewall-rules describe "$FIREWALL_RULE_NAME" --project "$PROJECT" >/dev/null 2>&1; then
  EXISTING_CIDR=$(gcloud compute firewall-rules describe "$FIREWALL_RULE_NAME" --project "$PROJECT" \
    --format="value(sourceRanges[0])")
  if [[ "$EXISTING_CIDR" != "${MY_IP}/32" ]]; then
    gcloud compute firewall-rules update "$FIREWALL_RULE_NAME" --project "$PROJECT" \
      --source-ranges="${MY_IP}/32" >/dev/null
    echo "Updated existing firewall rule's source range to ${MY_IP}/32" >&2
  else
    echo "Reusing existing firewall rule: $FIREWALL_RULE_NAME" >&2
  fi
else
  gcloud compute firewall-rules create "$FIREWALL_RULE_NAME" --project "$PROJECT" \
    --network=default --direction=INGRESS --action=ALLOW --rules=tcp:22 \
    --source-ranges="${MY_IP}/32" --target-tags="$NETWORK_TAG" \
    --description="Temporary: SSH from the provisioning machine only, for quern GPU qualification runs" >/dev/null
  echo "Created firewall rule: $FIREWALL_RULE_NAME (SSH from ${MY_IP}/32 only, scoped to instances tagged '$NETWORK_TAG')" >&2
fi

echo "Creating instance $INSTANCE_NAME..." >&2
gcloud compute instances create "$INSTANCE_NAME" --project "$PROJECT" --zone "$ZONE" \
  --machine-type "$MACHINE_TYPE" \
  --accelerator="$ACCELERATOR" \
  --maintenance-policy=TERMINATE --restart-on-failure=false \
  --image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT" \
  --boot-disk-size=60GB --boot-disk-type=pd-balanced \
  --tags="$NETWORK_TAG" \
  --labels="project=quern" >/dev/null

echo "Waiting for the instance to get a public IP..." >&2
PUBLIC_IP=""
for _ in $(seq 1 12); do
  PUBLIC_IP=$(gcloud compute instances describe "$INSTANCE_NAME" --project "$PROJECT" --zone "$ZONE" \
    --format="value(networkInterfaces[0].accessConfigs[0].natIP)" 2>/dev/null)
  [[ -n "$PUBLIC_IP" ]] && break
  sleep 5
done
if [[ -z "$PUBLIC_IP" ]]; then
  echo "Instance created but never got a public IP -- check it manually (gcloud compute instances describe $INSTANCE_NAME --zone $ZONE)." >&2
  exit 1
fi

cat > "$STATE_FILE" <<EOF
PROJECT=$PROJECT
ZONE=$ZONE
INSTANCE_NAME=$INSTANCE_NAME
PUBLIC_IP=$PUBLIC_IP
FIREWALL_RULE_NAME=$FIREWALL_RULE_NAME
EOF

echo "== Instance running ==" >&2
echo "  Instance:  $INSTANCE_NAME (zone $ZONE)" >&2
echo "  Public IP: $PUBLIC_IP" >&2
echo "  SSH:       gcloud compute ssh $INSTANCE_NAME --project $PROJECT --zone $ZONE" >&2
echo "             (gcloud manages the SSH key itself -- no .pem file to track, unlike the AWS script)" >&2
echo "State saved to: $STATE_FILE (teardown.sh reads it)" >&2
echo "SSH may take another 30-60s to actually accept connections after instance creation." >&2
