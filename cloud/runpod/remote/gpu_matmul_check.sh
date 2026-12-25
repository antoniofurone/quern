#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by run_gpu_qualification.sh
# over SSH, not meant to be run by hand unless debugging that script).
# Same purpose as cloud/aws/remote/gpu_matmul_check.sh and
# cloud/gcp/remote/gpu_matmul_check.sh -- see those files' own comments
# for what this is and isn't (not a throughput benchmark, not a model
# inference test). Kept as its own copy for the same reason as the GCP
# one: the three providers differ in exactly one real way (how/whether
# the cuBLAS runtime needs installing), not enough to be worth sharing
# code across three files that each need reading top to bottom anyway.
#
# One real difference from the other two providers' scripts: this one
# runs as root with no separate login step (RunPod pods are root by
# default), and the pod's own pytorch/CUDA image already has libcublas.so
# bundled -- confirmed live against a real pod on 2026-12-25, not assumed
# -- so the defensive check below is expected to always skip the install
# here, unlike on AWS where it's expected to always need it.
set -euo pipefail

BRANCH="${1:?usage: gpu_matmul_check.sh <git-branch-or-commit>}"
RESULT_FILE="$HOME/quern-gpu-qualify-result.txt"

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
} | tee "$RESULT_FILE"

echo "== Checking for cuBLAS runtime (matches quern's pinned cuda-12000 feature) ==" | tee -a "$RESULT_FILE"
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
