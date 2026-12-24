#!/usr/bin/env bash
# Launches a single on-demand GPU instance for a one-off qualification run
# (issue #61's "needs a real GPU to verify" gap, issue #66's "scripted, not
# manual curl-at-a-time" principle applied to cloud hardware, not just the
# local quern-serve qualification harness).
#
# Deliberately NOT meant to be left running: see teardown.sh, and prefer
# run_gpu_qualification.sh, which provisions, runs the test, downloads the
# result and *always* tears down (even on failure) in one call instead of
# three separate manual steps to get right under time pressure while an
# hourly bill is running.
#
# Region: eu-north-1 (Stockholm) -- picked by actually querying the AWS
# Price List API for every region's on-demand g4dn.xlarge price on
# 2026-12-24, not assumed: it came back cheapest in the EU at $0.558/hr,
# vs $0.587 (Ireland), $0.615 (London/Paris), $0.616 (Milan), $0.658
# (Frankfurt). Re-run that same query before relying on this if it's been
# a while -- on-demand prices do change.
#
# Instance: g4dn.xlarge (single NVIDIA T4). The only thing being verified
# right now (see run_gpu_qualification.sh) is whether `gpu::GpuMatmul`'s
# cuBLAS call produces correct numbers on *some* real CUDA device -- not
# a throughput benchmark -- so the cheapest real GPU available is the
# right instance size, not a bigger one "to be safe."
set -euo pipefail

REGION="${REGION:-eu-north-1}"
INSTANCE_TYPE="${INSTANCE_TYPE:-g4dn.xlarge}"
# "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)", looked up
# fresh in $REGION below rather than hardcoded: AMI ids are region-specific
# and this family is rebuilt often (the one found on 2026-12-24 was dated
# 20261222), so a stale hardcoded id would silently drift from "latest".
AMI_NAME_PATTERN="Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*"
KEY_NAME="${KEY_NAME:-quern-gpu-test}"
SG_NAME="${SG_NAME:-quern-gpu-test-sg}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="$SCRIPT_DIR/.state"
KEYS_DIR="$SCRIPT_DIR/.keys"
mkdir -p "$STATE_DIR" "$KEYS_DIR"
chmod 700 "$KEYS_DIR"

STATE_FILE="$STATE_DIR/instance.env"
if [[ -f "$STATE_FILE" ]]; then
  echo "A tracked instance already exists ($STATE_FILE) -- run teardown.sh first, or inspect/remove that file if it's stale." >&2
  exit 1
fi

echo "== Region: $REGION, instance type: $INSTANCE_TYPE ==" >&2

AMI_ID=$(aws ec2 describe-images --region "$REGION" --owners amazon \
  --filters "Name=name,Values=$AMI_NAME_PATTERN" "Name=state,Values=available" \
  --query 'sort_by(Images, &CreationDate)[-1].ImageId' --output text)
if [[ -z "$AMI_ID" || "$AMI_ID" == "None" ]]; then
  echo "No matching AMI found in $REGION for pattern: $AMI_NAME_PATTERN" >&2
  exit 1
fi
echo "AMI: $AMI_ID" >&2

KEY_FILE="$KEYS_DIR/${KEY_NAME}.pem"
if aws ec2 describe-key-pairs --region "$REGION" --key-names "$KEY_NAME" >/dev/null 2>&1; then
  if [[ ! -f "$KEY_FILE" ]]; then
    echo "Key pair '$KEY_NAME' already exists in $REGION but the private key isn't at $KEY_FILE -- delete the AWS-side key pair first (aws ec2 delete-key-pair) if it's safe to, or pick a different KEY_NAME." >&2
    exit 1
  fi
  echo "Reusing existing key pair: $KEY_NAME" >&2
else
  aws ec2 create-key-pair --region "$REGION" --key-name "$KEY_NAME" \
    --query 'KeyMaterial' --output text > "$KEY_FILE"
  chmod 400 "$KEY_FILE"
  echo "Created key pair: $KEY_NAME -> $KEY_FILE" >&2
fi

VPC_ID=$(aws ec2 describe-vpcs --region "$REGION" --filters "Name=is-default,Values=true" \
  --query 'Vpcs[0].VpcId' --output text)
if [[ -z "$VPC_ID" || "$VPC_ID" == "None" ]]; then
  echo "No default VPC in $REGION -- this script doesn't set up a non-default one." >&2
  exit 1
fi

MY_IP=$(curl -s https://checkip.amazonaws.com)
if [[ -z "$MY_IP" ]]; then
  echo "Couldn't determine this machine's public IP (needed to scope the SSH security group rule)." >&2
  exit 1
fi
echo "Caller IP for SSH ingress: ${MY_IP}/32" >&2

SG_ID=$(aws ec2 describe-security-groups --region "$REGION" \
  --filters "Name=group-name,Values=$SG_NAME" "Name=vpc-id,Values=$VPC_ID" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
if [[ -z "$SG_ID" || "$SG_ID" == "None" ]]; then
  SG_ID=$(aws ec2 create-security-group --region "$REGION" --group-name "$SG_NAME" \
    --description "Temporary: SSH from the provisioning machine only, for quern GPU qualification runs" \
    --vpc-id "$VPC_ID" --query 'GroupId' --output text)
  aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG_ID" \
    --protocol tcp --port 22 --cidr "${MY_IP}/32" >/dev/null
  echo "Created security group: $SG_ID (SSH from ${MY_IP}/32 only)" >&2
else
  echo "Reusing existing security group: $SG_ID" >&2
  # Keep the SSH rule pointed at *this* run's caller IP, in case it changed
  # since the group was created (e.g. a previous run from a different network).
  EXISTING_CIDR=$(aws ec2 describe-security-groups --region "$REGION" --group-ids "$SG_ID" \
    --query "SecurityGroups[0].IpPermissions[?FromPort==\`22\`].IpRanges[0].CidrIp" --output text 2>/dev/null || true)
  if [[ "$EXISTING_CIDR" != "${MY_IP}/32" ]]; then
    if [[ -n "$EXISTING_CIDR" && "$EXISTING_CIDR" != "None" ]]; then
      aws ec2 revoke-security-group-ingress --region "$REGION" --group-id "$SG_ID" \
        --protocol tcp --port 22 --cidr "$EXISTING_CIDR" >/dev/null || true
    fi
    aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG_ID" \
      --protocol tcp --port 22 --cidr "${MY_IP}/32" >/dev/null
    echo "Updated SSH ingress rule to ${MY_IP}/32" >&2
  fi
fi

# 80GB, not a smaller "should be plenty" guess: this AMI's own root
# snapshot requires >=75GB (found the hard way -- RunInstances rejects
# anything smaller with InvalidBlockDeviceMapping, naming the actual
# minimum). gp3 storage is cheap relative to the GPU-hour itself, so a
# little headroom above that floor costs effectively nothing extra for a
# run lasting minutes.
INSTANCE_ID=$(aws ec2 run-instances --region "$REGION" \
  --image-id "$AMI_ID" --instance-type "$INSTANCE_TYPE" \
  --key-name "$KEY_NAME" --security-group-ids "$SG_ID" \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":80,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=quern-gpu-test},{Key=project,Value=quern}]' \
  --query 'Instances[0].InstanceId' --output text)
echo "Launched instance: $INSTANCE_ID" >&2

echo "Waiting for the instance to enter 'running' state..." >&2
aws ec2 wait instance-running --region "$REGION" --instance-ids "$INSTANCE_ID"

PUBLIC_IP=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

cat > "$STATE_FILE" <<EOF
REGION=$REGION
INSTANCE_ID=$INSTANCE_ID
PUBLIC_IP=$PUBLIC_IP
KEY_NAME=$KEY_NAME
KEY_FILE=$KEY_FILE
SG_ID=$SG_ID
SG_NAME=$SG_NAME
EOF

echo "== Instance running ==" >&2
echo "  Instance ID: $INSTANCE_ID" >&2
echo "  Public IP:   $PUBLIC_IP" >&2
echo "  SSH:         ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new ubuntu@$PUBLIC_IP" >&2
echo "State saved to: $STATE_FILE (teardown.sh reads it)" >&2
echo "SSH may take another 30-60s to actually accept connections after 'running'." >&2
