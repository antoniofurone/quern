#!/usr/bin/env bash
# Runs ON the GCE instance (uploaded and invoked by
# run_gpu_qualification.sh over SSH, not meant to be run by hand unless
# debugging that script). Identical purpose and identical test as
# cloud/aws/remote/gpu_matmul_check.sh -- see that file's own comment for
# why this exists and what it isn't (not a throughput benchmark, not a
# model inference test). Kept as its own copy rather than shared with the
# AWS version because the two differ in exactly one step (how the cuBLAS
# runtime package gets installed, see below) and a provider-specific
# script that reads top to bottom is worth more here than deduplicating
# five similar lines across two files neither of which changes often.
set -euo pipefail

BRANCH="${1:?usage: gpu_matmul_check.sh <git-branch-or-commit>}"
RESULT_FILE="$HOME/quern-gpu-qualify-result.txt"

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
} | tee "$RESULT_FILE"

echo "== Checking for cuBLAS runtime (matches quern's pinned cuda-12000 feature) ==" | tee -a "$RESULT_FILE"
# Unlike the AWS AMI this project also uses (a driver-only base image),
# GCP's "common-cu*" Deep Learning VM family may already bundle the full
# CUDA toolkit libraries alongside the driver -- checked, not assumed:
# skip the install entirely if libcublas.so is already on the loader
# path. If it's genuinely missing, install just the "cuda-libraries"
# meta-package (not cuda-toolkit, which also pulls in nvcc/the compiler
# and isn't needed: cudarc's dynamic-loading never compiles or links
# against CUDA, only dlopens the .so at runtime).
if ldconfig -p | grep -q libcublas.so; then
  echo "libcublas.so already present -- skipping install" | tee -a "$RESULT_FILE"
else
  distro_codename="$(. /etc/os-release && echo "${VERSION_ID}" | tr -d '.')"
  KEYRING_DEB="cuda-keyring_1.1-1_all.deb"
  curl -fsSL -o "/tmp/$KEYRING_DEB" \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${distro_codename}/x86_64/$KEYRING_DEB"
  sudo dpkg -i "/tmp/$KEYRING_DEB"
  sudo apt-get update -qq
  sudo apt-get install -y -qq cuda-libraries-12-0 2>&1 | tail -20
fi

echo "== Installing Rust (rustup, stable) ==" | tee -a "$RESULT_FILE"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
source "$HOME/.cargo/env"
rustc --version | tee -a "$RESULT_FILE"

echo "== Cloning quern @ $BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern"
cd "$HOME/quern"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== cargo test --release --features gpu gpu:: ==" | tee -a "$RESULT_FILE"
set +e
cargo test --release --features gpu gpu:: -- --nocapture 2>&1 | tee -a "$RESULT_FILE"
TEST_EXIT=${PIPESTATUS[0]}
set -e

echo "== RESULT_MARKER exit=$TEST_EXIT ==" | tee -a "$RESULT_FILE"
exit "$TEST_EXIT"
