#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_qwen2_llama_lm_head_gpu_qualification.sh over SSH, not meant to be
# run by hand unless debugging that script). Issue #125/PR #126: llama.rs's
# and qwen2.rs's tied-embedding lm_head projection now routes through
# gpu::Matmul::matmul_wt_cached_bf16_or_f32 instead of a CPU-only loop --
# the same dispatcher every other weight matmul already used. That PR's
# own description left the real question open (no CUDA device available
# where it was written): is --gpu still correct, is lm_head's own GPU
# path actually worth it (host<->device cost for a 1xD input every
# single token, not prefill-batched), and what does caching the whole
# embedding table on the GPU for the first time do to VRAM headroom.
#
# Answered here by building BOTH branches on the same pod and running
# each the same way (same prompt/seed/model/--gpu), so base-vs-PR is an
# apples-to-apples comparison, not a before/after across different
# hardware. Correctness is cross-checked two ways: the PR branch's own
# output must still be coherent, sensible text (same sanity bar as any
# --gpu qualification), and PR vs base output is diffed (informational,
# not pass/fail -- see diff_branches's own comment for why, same
# floating-point-accumulation-order caveat as every other CPU-vs-GPU
# diff in this directory).
#
# Also runs the same base-vs-PR comparison under --quantize: before PR
# #126, the old hand-rolled lm_head loop always called the plain f32
# tensor view directly, bypassing quantization entirely for that one
# matmul regardless of --quantize -- it worked, just never actually
# used the int8 weights. matmul_wt_cached_bf16_or_f32's int8_w() closure
# means lm_head now exercises the GPU int8-cached path for the first
# time whenever --quantize is also set, a genuinely new code path this
# script's plain --gpu runs above don't touch at all.
#
# Also runs plain --gpu base-vs-PR on Llama-3.1-8B (issue #132): #125/
# #126's own qualification run (this script, pre-#132) only covered
# Qwen2.5-0.5B and Llama-3.2-1B, leaving performance-summary.md's
# Llama-3.1-8B row on its pre-fix #85 number. Same llama.rs code path,
# so a comparable speedup is expected here too, not assumed. No
# --quantize variant for this one -- the pre-fix #85 row being
# superseded was plain --gpu only, so that's the only number this
# closes the gap on. Llama-3.1-8B is gated like Llama-3.2-1B (same
# token), but its access grant can lag behind acceptance (seen in
# gpu_forward_pass_check_qwen2_llama.sh, issue #85) -- downloaded with
# the same graceful skip-not-abort handling that file uses, rather than
# failing the whole run over it.
#
# Same cuBLAS-runtime-presence / Rust-toolchain setup as
# gpu_forward_pass_check_qwen2_llama.sh. VRAM sampling loop copied from
# qwen3_moe_gpu_vram_check.sh (issue #84) -- see that file's own comment
# for why stderr must stay redirected away from the backgrounded
# sampler.
set -euo pipefail

BASE_BRANCH="${1:?usage: gpu_lm_head_check_qwen2_llama.sh <base-branch> <pr-branch>}"
PR_BRANCH="${2:?usage: gpu_lm_head_check_qwen2_llama.sh <base-branch> <pr-branch>}"
RESULT_FILE="$HOME/quern-gpu-lm-head-qwen2-llama-result.txt"
MEM_LOG_PREFIX="$HOME/quern-gpu-lm-head-memlog"
PROMPT="Explain in one sentence why the sky is blue."

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== base=$BASE_BRANCH pr=$PR_BRANCH =="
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

command -v python3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3; }

echo "== Cloning quern @ $BASE_BRANCH (also used to fetch the shared model downloads below) ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$BASE_BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern-base"

echo "== Downloading Qwen2.5-0.5B (ungated, no token needed) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern-base/scripts/fetch_hf_model.py" --repo Qwen/Qwen2.5-0.5B --out "$HOME/shared_models/Qwen2.5-0.5B" 2>&1 | tee -a "$RESULT_FILE"
QWEN2_FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$QWEN2_FETCH_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$QWEN2_FETCH_EXIT (Qwen2.5-0.5B download failed) ==" | tee -a "$RESULT_FILE"
  exit "$QWEN2_FETCH_EXIT"
fi

echo "== Downloading Llama-3.2-1B (gated -- using ~/.hf_token, scp'd in by the orchestrator, not logged) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern-base/scripts/fetch_hf_model.py" --repo meta-llama/Llama-3.2-1B --out "$HOME/shared_models/Llama-3.2-1B" --token-file "$HOME/.hf_token" 2>&1 | tee -a "$RESULT_FILE"
LLAMA_FETCH_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$LLAMA_FETCH_EXIT" -ne 0 ]]; then
  rm -f "$HOME/.hf_token"
  echo "== RESULT_MARKER exit=$LLAMA_FETCH_EXIT (Llama-3.2-1B download failed -- check the token was forwarded and has accepted the license) ==" | tee -a "$RESULT_FILE"
  exit "$LLAMA_FETCH_EXIT"
fi

echo "== Downloading Llama-3.1-8B (gated, same token -- issue #132) ==" | tee -a "$RESULT_FILE"
set +e
python3 "$HOME/quern-base/scripts/fetch_hf_model.py" --repo meta-llama/Llama-3.1-8B --out "$HOME/shared_models/Llama-3.1-8B" --token-file "$HOME/.hf_token" 2>&1 | tee -a "$RESULT_FILE"
LLAMA8B_FETCH_EXIT=${PIPESTATUS[0]}
set -e
rm -f "$HOME/.hf_token"
LLAMA8B_AVAILABLE=1
if [[ "$LLAMA8B_FETCH_EXIT" -ne 0 ]]; then
  echo "== Llama-3.1-8B download failed (exit=$LLAMA8B_FETCH_EXIT) -- skipping its qualification below, not aborting the run. See gpu_forward_pass_check_qwen2_llama.sh's own doc comment: Meta's access grant for this repo may not have propagated yet. ==" | tee -a "$RESULT_FILE"
  LLAMA8B_AVAILABLE=0
fi

echo "== Building $BASE_BRANCH ($(cd "$HOME/quern-base" && git rev-parse HEAD)) ==" | tee -a "$RESULT_FILE"
cd "$HOME/quern-base"
set +e
cargo build --release --features gpu 2>&1 | tail -20 | tee -a "$RESULT_FILE"
BASE_BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$BASE_BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$BASE_BUILD_EXIT ($BASE_BRANCH build failed) ==" | tee -a "$RESULT_FILE"
  exit "$BASE_BUILD_EXIT"
fi

echo "== Cloning and building $PR_BRANCH ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$PR_BRANCH" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern-pr"
cd "$HOME/quern-pr"
echo "$(git rev-parse HEAD)" | tee -a "$RESULT_FILE"
set +e
cargo build --release --features gpu 2>&1 | tail -20 | tee -a "$RESULT_FILE"
PR_BUILD_EXIT=${PIPESTATUS[0]}
set -e
if [[ "$PR_BUILD_EXIT" -ne 0 ]]; then
  echo "== RESULT_MARKER exit=$PR_BUILD_EXIT ($PR_BRANCH build failed) ==" | tee -a "$RESULT_FILE"
  exit "$PR_BUILD_EXIT"
fi

# $1: branch tag (base/pr), $2: repo dir, $3: model tag (qwen2/llama/
# qwen2-quant/llama-quant), $4: model dir, $5: extra quern flags beyond
# --gpu (e.g. "--quantize", or "" for none). Writes
# $OUT_FILE/$LOG_FILE/$MEM_LOG as globals for the caller to inspect
# afterwards (diff_branches, peak-VRAM reporting).
run_with_vram() {
  local branch_tag="$1" repo_dir="$2" model_tag="$3" model_dir="$4" extra_flags="${5:-}"
  OUT_FILE="/tmp/${branch_tag}_${model_tag}.out"
  LOG_FILE="/tmp/${branch_tag}_${model_tag}.log"
  MEM_LOG="${MEM_LOG_PREFIX}-${branch_tag}-${model_tag}.csv"
  echo "== CLI run: $branch_tag / $model_tag (--gpu $extra_flags) ==" | tee -a "$RESULT_FILE"
  (
    echo "timestamp,memory.used_mib,memory.total_mib,utilization.gpu_pct"
    while true; do
      echo "$(date -u +%FT%T.%3NZ),$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"
      sleep 1
    done
  ) >"$MEM_LOG" 2>&1 &
  local sampler_pid=$!
  disown "$sampler_pid" 2>/dev/null || true
  set +e
  # shellcheck disable=SC2086
  QUERN_LOG_FORMAT=json "$repo_dir/target/release/quern" --model-dir "$model_dir" \
    --seed 42 --temp 0 --max 64 --gpu $extra_flags "$PROMPT" >"$OUT_FILE" 2>"$LOG_FILE"
  local exit_code=$?
  set -e
  kill "$sampler_pid" 2>/dev/null || true
  echo "exit=$exit_code" | tee -a "$RESULT_FILE"
  cat "$OUT_FILE" | tee -a "$RESULT_FILE"
  grep '"generation complete"' "$LOG_FILE" | tail -1 | tee -a "$RESULT_FILE" || echo "(no 'generation complete' line found)" | tee -a "$RESULT_FILE"
  echo "peak VRAM used (MiB): $(awk -F, 'NR>1{print $2}' "$MEM_LOG" | sort -n | tail -1)" | tee -a "$RESULT_FILE"
  return "$exit_code"
}

check_gpu_activated() {
  local label="$1" log_file="$2"
  if grep -qi "GPU active for matmul" "$log_file"; then
    echo "CONFIRMED ($label): --gpu run logged 'GPU active for matmul (cuBLAS)'" | tee -a "$RESULT_FILE"
    return 0
  else
    echo "WARNING ($label): 'GPU active for matmul' not found -- may have silently fallen back to CPU" | tee -a "$RESULT_FILE"
    return 1
  fi
}

check_no_fallback() {
  # Specifically the per-call GPU->CPU fallback path (device alloc
  # failure under VRAM pressure, per gpu.rs's own doc comment) -- the
  # one risk unique to this change, since the embedding table never
  # entered either weight cache before PR #126.
  local label="$1" log_file="$2" n
  n=$(grep -ci "falling back to the CPU" "$log_file" || true)
  echo "mid-run GPU->CPU fallback count ($label): $n" | tee -a "$RESULT_FILE"
  [[ "$n" -eq 0 ]]
}

diff_branches() {
  # $1: label, $2: base stdout, $3: pr stdout
  echo "== Token-for-token diff ($1, $BASE_BRANCH vs $PR_BRANCH, both --gpu) ==" | tee -a "$RESULT_FILE"
  echo "Not necessarily an exact match: cuBLAS accumulates floating-point sums" | tee -a "$RESULT_FILE"
  echo "in a different order through the new matmul_wt_cached_bf16_or_f32 path" | tee -a "$RESULT_FILE"
  echo "than the old hand-rolled loop did. Recorded as information, not pass/fail --" | tee -a "$RESULT_FILE"
  echo "the question is whether it still reads as the same coherent sentence." | tee -a "$RESULT_FILE"
  if diff -u "$2" "$3" | tee -a "$RESULT_FILE"; then
    echo "MATCH ($1): $PR_BRANCH produced byte-identical output to $BASE_BRANCH" | tee -a "$RESULT_FILE"
  else
    echo "DIVERGED ($1): see diff above -- read both lines and judge coherence, not just equality" | tee -a "$RESULT_FILE"
  fi
}

BASE_QWEN2_EXIT=0
run_with_vram base "$HOME/quern-base" qwen2 "$HOME/shared_models/Qwen2.5-0.5B" || BASE_QWEN2_EXIT=$?
BASE_QWEN2_OUT="$OUT_FILE"; BASE_QWEN2_LOG="$LOG_FILE"

PR_QWEN2_EXIT=0
run_with_vram pr "$HOME/quern-pr" qwen2 "$HOME/shared_models/Qwen2.5-0.5B" || PR_QWEN2_EXIT=$?
PR_QWEN2_OUT="$OUT_FILE"; PR_QWEN2_LOG="$LOG_FILE"
PR_QWEN2_GPU_ACTIVATED=0
check_gpu_activated "qwen2/pr" "$PR_QWEN2_LOG" || PR_QWEN2_GPU_ACTIVATED=$?
PR_QWEN2_NO_FALLBACK=0
check_no_fallback "qwen2/pr" "$PR_QWEN2_LOG" || PR_QWEN2_NO_FALLBACK=$?
diff_branches "Qwen2.5-0.5B" "$BASE_QWEN2_OUT" "$PR_QWEN2_OUT"

BASE_LLAMA_EXIT=0
run_with_vram base "$HOME/quern-base" llama "$HOME/shared_models/Llama-3.2-1B" || BASE_LLAMA_EXIT=$?
BASE_LLAMA_OUT="$OUT_FILE"; BASE_LLAMA_LOG="$LOG_FILE"

PR_LLAMA_EXIT=0
run_with_vram pr "$HOME/quern-pr" llama "$HOME/shared_models/Llama-3.2-1B" || PR_LLAMA_EXIT=$?
PR_LLAMA_OUT="$OUT_FILE"; PR_LLAMA_LOG="$LOG_FILE"
PR_LLAMA_GPU_ACTIVATED=0
check_gpu_activated "llama/pr" "$PR_LLAMA_LOG" || PR_LLAMA_GPU_ACTIVATED=$?
PR_LLAMA_NO_FALLBACK=0
check_no_fallback "llama/pr" "$PR_LLAMA_LOG" || PR_LLAMA_NO_FALLBACK=$?
diff_branches "Llama-3.2-1B" "$BASE_LLAMA_OUT" "$PR_LLAMA_OUT"

# --- Llama-3.1-8B, plain --gpu only (issue #132) -- see this file's own
# doc comment for why no --quantize variant here. Guarded by
# LLAMA8B_AVAILABLE since the gated download can fail even with a valid
# token if Meta's access grant hasn't propagated yet (same risk
# gpu_forward_pass_check_qwen2_llama.sh documents for issue #85). ---
BASE_LLAMA8B_EXIT=0
PR_LLAMA8B_EXIT=0
PR_LLAMA8B_GPU_ACTIVATED=0
PR_LLAMA8B_NO_FALLBACK=0
if [[ "$LLAMA8B_AVAILABLE" -eq 1 ]]; then
  run_with_vram base "$HOME/quern-base" llama8b "$HOME/shared_models/Llama-3.1-8B" || BASE_LLAMA8B_EXIT=$?
  BASE_LLAMA8B_OUT="$OUT_FILE"; BASE_LLAMA8B_LOG="$LOG_FILE"

  run_with_vram pr "$HOME/quern-pr" llama8b "$HOME/shared_models/Llama-3.1-8B" || PR_LLAMA8B_EXIT=$?
  PR_LLAMA8B_OUT="$OUT_FILE"; PR_LLAMA8B_LOG="$LOG_FILE"
  check_gpu_activated "llama8b/pr" "$PR_LLAMA8B_LOG" || PR_LLAMA8B_GPU_ACTIVATED=$?
  check_no_fallback "llama8b/pr" "$PR_LLAMA8B_LOG" || PR_LLAMA8B_NO_FALLBACK=$?
  diff_branches "Llama-3.1-8B" "$BASE_LLAMA8B_OUT" "$PR_LLAMA8B_OUT"
else
  echo "== Skipping Llama-3.1-8B qualification: download unavailable this run ==" | tee -a "$RESULT_FILE"
fi

# --- Same comparison again, under --quantize (int8 weights) -- the
# genuinely new code path for lm_head this PR adds (see this file's
# own doc comment above for why the old loop never touched it). ---
BASE_QWEN2Q_EXIT=0
run_with_vram base "$HOME/quern-base" qwen2-quant "$HOME/shared_models/Qwen2.5-0.5B" "--quantize" || BASE_QWEN2Q_EXIT=$?
BASE_QWEN2Q_OUT="$OUT_FILE"; BASE_QWEN2Q_LOG="$LOG_FILE"

PR_QWEN2Q_EXIT=0
run_with_vram pr "$HOME/quern-pr" qwen2-quant "$HOME/shared_models/Qwen2.5-0.5B" "--quantize" || PR_QWEN2Q_EXIT=$?
PR_QWEN2Q_OUT="$OUT_FILE"; PR_QWEN2Q_LOG="$LOG_FILE"
PR_QWEN2Q_GPU_ACTIVATED=0
check_gpu_activated "qwen2-quant/pr" "$PR_QWEN2Q_LOG" || PR_QWEN2Q_GPU_ACTIVATED=$?
PR_QWEN2Q_NO_FALLBACK=0
check_no_fallback "qwen2-quant/pr" "$PR_QWEN2Q_LOG" || PR_QWEN2Q_NO_FALLBACK=$?
diff_branches "Qwen2.5-0.5B --quantize" "$BASE_QWEN2Q_OUT" "$PR_QWEN2Q_OUT"

BASE_LLAMAQ_EXIT=0
run_with_vram base "$HOME/quern-base" llama-quant "$HOME/shared_models/Llama-3.2-1B" "--quantize" || BASE_LLAMAQ_EXIT=$?
BASE_LLAMAQ_OUT="$OUT_FILE"; BASE_LLAMAQ_LOG="$LOG_FILE"

PR_LLAMAQ_EXIT=0
run_with_vram pr "$HOME/quern-pr" llama-quant "$HOME/shared_models/Llama-3.2-1B" "--quantize" || PR_LLAMAQ_EXIT=$?
PR_LLAMAQ_OUT="$OUT_FILE"; PR_LLAMAQ_LOG="$LOG_FILE"
PR_LLAMAQ_GPU_ACTIVATED=0
check_gpu_activated "llama-quant/pr" "$PR_LLAMAQ_LOG" || PR_LLAMAQ_GPU_ACTIVATED=$?
PR_LLAMAQ_NO_FALLBACK=0
check_no_fallback "llama-quant/pr" "$PR_LLAMAQ_LOG" || PR_LLAMAQ_NO_FALLBACK=$?
diff_branches "Llama-3.2-1B --quantize" "$BASE_LLAMAQ_OUT" "$PR_LLAMAQ_OUT"

echo "== Decode throughput, base vs PR (see each run's own 'generation complete' line above for the full figure) ==" | tee -a "$RESULT_FILE"
# Explicit pairs, not a tag-driven ${tag^^} loop: a hyphenated tag like
# "qwen2-quant" isn't a legal bash variable-name fragment, and silently
# building "BASE_QWEN2-QUANT_LOG" would just read as empty via `${!...}`
# instead of failing loudly.
for pair in "qwen2:BASE_QWEN2_LOG:PR_QWEN2_LOG" "llama:BASE_LLAMA_LOG:PR_LLAMA_LOG" \
            "qwen2-quant:BASE_QWEN2Q_LOG:PR_QWEN2Q_LOG" "llama-quant:BASE_LLAMAQ_LOG:PR_LLAMAQ_LOG"; do
  IFS=: read -r label base_log_var pr_log_var <<<"$pair"
  echo "-- $label --" | tee -a "$RESULT_FILE"
  echo "base:" | tee -a "$RESULT_FILE"
  grep -o '"decode_tokens_per_sec":[0-9.]*' "${!base_log_var}" | tail -1 | tee -a "$RESULT_FILE"
  echo "pr:" | tee -a "$RESULT_FILE"
  grep -o '"decode_tokens_per_sec":[0-9.]*' "${!pr_log_var}" | tail -1 | tee -a "$RESULT_FILE"
done
if [[ "$LLAMA8B_AVAILABLE" -eq 1 ]]; then
  echo "-- llama8b --" | tee -a "$RESULT_FILE"
  echo "base:" | tee -a "$RESULT_FILE"
  grep -o '"decode_tokens_per_sec":[0-9.]*' "$BASE_LLAMA8B_LOG" | tail -1 | tee -a "$RESULT_FILE"
  echo "pr:" | tee -a "$RESULT_FILE"
  grep -o '"decode_tokens_per_sec":[0-9.]*' "$PR_LLAMA8B_LOG" | tail -1 | tee -a "$RESULT_FILE"
fi

# Overall pass/fail: every run exited 0, and every PR-branch GPU path
# activated with no mid-run fallback (plain and --quantize alike). The
# base-vs-PR output diffs and throughput comparisons are informational
# only (see their own sections above), same convention as every other
# qualification script here.
OVERALL_EXIT=0
if [[ "$BASE_QWEN2_EXIT" -ne 0 || "$PR_QWEN2_EXIT" -ne 0 || "$PR_QWEN2_GPU_ACTIVATED" -ne 0 || "$PR_QWEN2_NO_FALLBACK" -ne 0 \
   || "$BASE_LLAMA_EXIT" -ne 0 || "$PR_LLAMA_EXIT" -ne 0 || "$PR_LLAMA_GPU_ACTIVATED" -ne 0 || "$PR_LLAMA_NO_FALLBACK" -ne 0 \
   || "$BASE_QWEN2Q_EXIT" -ne 0 || "$PR_QWEN2Q_EXIT" -ne 0 || "$PR_QWEN2Q_GPU_ACTIVATED" -ne 0 || "$PR_QWEN2Q_NO_FALLBACK" -ne 0 \
   || "$BASE_LLAMAQ_EXIT" -ne 0 || "$PR_LLAMAQ_EXIT" -ne 0 || "$PR_LLAMAQ_GPU_ACTIVATED" -ne 0 || "$PR_LLAMAQ_NO_FALLBACK" -ne 0 \
   || ( "$LLAMA8B_AVAILABLE" -eq 1 && ( "$BASE_LLAMA8B_EXIT" -ne 0 || "$PR_LLAMA8B_EXIT" -ne 0 || "$PR_LLAMA8B_GPU_ACTIVATED" -ne 0 || "$PR_LLAMA8B_NO_FALLBACK" -ne 0 ) ) ]]; then
  OVERALL_EXIT=1
fi

echo "== RESULT_MARKER exit=$OVERALL_EXIT (base_qwen2=$BASE_QWEN2_EXIT pr_qwen2=$PR_QWEN2_EXIT pr_qwen2_gpu_activated=$PR_QWEN2_GPU_ACTIVATED pr_qwen2_no_fallback=$PR_QWEN2_NO_FALLBACK base_llama=$BASE_LLAMA_EXIT pr_llama=$PR_LLAMA_EXIT pr_llama_gpu_activated=$PR_LLAMA_GPU_ACTIVATED pr_llama_no_fallback=$PR_LLAMA_NO_FALLBACK base_qwen2_quant=$BASE_QWEN2Q_EXIT pr_qwen2_quant=$PR_QWEN2Q_EXIT pr_qwen2_quant_gpu_activated=$PR_QWEN2Q_GPU_ACTIVATED pr_qwen2_quant_no_fallback=$PR_QWEN2Q_NO_FALLBACK base_llama_quant=$BASE_LLAMAQ_EXIT pr_llama_quant=$PR_LLAMAQ_EXIT pr_llama_quant_gpu_activated=$PR_LLAMAQ_GPU_ACTIVATED pr_llama_quant_no_fallback=$PR_LLAMAQ_NO_FALLBACK llama8b_available=$LLAMA8B_AVAILABLE base_llama8b=$BASE_LLAMA8B_EXIT pr_llama8b=$PR_LLAMA8B_EXIT pr_llama8b_gpu_activated=$PR_LLAMA8B_GPU_ACTIVATED pr_llama8b_no_fallback=$PR_LLAMA8B_NO_FALLBACK) ==" | tee -a "$RESULT_FILE"
exit "$OVERALL_EXIT"
