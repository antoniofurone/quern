#!/usr/bin/env bash
# Runs ON the EC2 instance (uploaded and invoked by run_gpu_qualification.sh
# over SSH, not meant to be run by hand unless debugging that script).
# Answers exactly one question issue #61 couldn't answer on the project's
# own dev machine (no GPU at all there): does `gpu::GpuMatmul::matmul_wt`'s
# hand-derived cuBLAS GEMM call produce correct numbers on a real CUDA
# device? Nothing about throughput or model inference yet -- see this
# repo's cloud/aws/README.md for why that's a deliberately separate,
# later question.
set -euo pipefail

BRANCH="${1:?usage: gpu_matmul_check.sh <git-branch-or-commit>}"
RESULT_FILE="$HOME/quern-gpu-qualify-result.txt"

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== nvidia-smi =="
  nvidia-smi || echo "(nvidia-smi failed -- no driver, or no GPU attached)"
} | tee "$RESULT_FILE"

echo "== Checking for cuBLAS runtime (matches quern's pinned cuda-12000 feature) ==" | tee -a "$RESULT_FILE"
# The AMI's NVIDIA driver provides libcuda.so; it does NOT provide
# libcublas.so -- that's a separate package normally bundled with the full
# CUDA toolkit. Checked, not assumed, so this stays correct if the AMI
# family ever starts bundling it: skip the install if libcublas.so is
# already on the loader path. If it's genuinely missing, install just
# the "cuda-libraries" meta-package (not cuda-toolkit, which also pulls
# in nvcc/the compiler and isn't needed: cudarc's dynamic-loading never
# compiles or links against CUDA, only dlopens the .so at runtime).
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
