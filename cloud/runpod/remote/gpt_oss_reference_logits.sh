#!/usr/bin/env bash
# Runs ON the RunPod pod (uploaded and invoked by
# run_gpt_oss_reference_logits.sh over SSH).
#
# Issue #134 / #159's pattern: fills in gpt_oss.rs's
# `logits_match_real_transformers_reference` test, currently a
# placeholder, with real top-8 next-token logits computed by the real
# Hugging Face `transformers` library over the BF16 mirror checkpoint,
# for the exact token ids quern's own tokenizer produces for "The quick
# brown fox" -- see that test's own doc comment and
# scripts/reference_logits.py's docstring for why (a systematic bug
# that still produces coherent-looking output wouldn't be caught by
# any of this module's other tests).
#
# gpt-oss-20b has ~21B total parameters; loaded at f32 (same precision
# quern itself always computes at) that's ~84GB of weights alone, so
# this needs a large-RAM pod -- run_gpt_oss_reference_logits.sh should
# be invoked with a GPU_ID whose pod has enough system RAM (not VRAM;
# transformers here runs on CPU, no .to("cuda") in reference_logits.py).
set -euo pipefail

REF="${1:?usage: gpt_oss_reference_logits.sh <ref> [hf-repo]}"
MODEL_REPO="${2:-unsloth/gpt-oss-20b-BF16}"
MODEL_DIR_NAME="$(basename "$MODEL_REPO")"
# Unlike this project's other gpt-oss RunPod scripts (which pass
# --model-dir explicitly to the quern binary, bypassing any default),
# `load_real_model()`'s `#[ignore]`d test hardcodes the relative path
# "models/gpt-oss-20b-BF16", resolved against `cargo test`'s own
# working directory at run time -- i.e. the quern checkout itself, not
# $HOME. Has to live there, confirmed the hard way when this script's
# first real run downloaded to $HOME/models instead and the test
# reported the checkpoint "not present".
MODEL_DIR="$HOME/quern/models/$MODEL_DIR_NAME"
RESULT_FILE="$HOME/quern-gpt-oss-reflogits-result.txt"

{
  echo "== $(date -u +%FT%TZ) =="
  echo "== Reference logits: ref=$REF, model=$MODEL_REPO =="
  echo "== free -h =="
  free -h
} | tee "$RESULT_FILE"

command -v python3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3; }
command -v pip3 >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq python3-pip; }

echo "== Installing Rust (rustup, stable) ==" | tee -a "$RESULT_FILE"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
source "$HOME/.cargo/env"
rustc --version | tee -a "$RESULT_FILE"

echo "== Cloning $REF ==" | tee -a "$RESULT_FILE"
git clone --quiet --branch "$REF" --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern" 2>/dev/null || \
  (git clone --quiet https://github.com/antoniofurone/quern.git "$HOME/quern" && cd "$HOME/quern" && git checkout --quiet "$REF")
cd "$HOME/quern"
git rev-parse HEAD | tee -a "$RESULT_FILE"

echo "== Downloading $MODEL_REPO (~38GB) ==" | tee -a "$RESULT_FILE"
python3 scripts/fetch_hf_model.py --repo "$MODEL_REPO" --out "$MODEL_DIR" 2>&1 | tee -a "$RESULT_FILE"

echo "== Step 1: extract quern's own token ids for 'The quick brown fox' ==" | tee -a "$RESULT_FILE"
# Temporarily insert a file write right after the test's own `let toks
# = ...` line, run just that ignored test to get the ids quern's
# tokenizer actually produces, then revert the insertion -- this is
# scripts/reference_logits.py's own documented way to get ids that are
# guaranteed to match quern's hand-rolled tokenizer exactly. Writes to
# a file rather than eprintln!: this script's own first real run added
# an eprintln here expecting it in the test binary's own output, but
# it never appeared there at all (even with --nocapture) -- a file
# write sidesteps whatever test-harness output-capturing quirk that
# was, since it doesn't depend on any stream the harness might touch.
TOKEN_IDS_FILE="$HOME/quern-gpt-oss-token-ids.txt"
rm -f "$TOKEN_IDS_FILE"
# The marker line (`let toks: Vec<usize> = bpe.encode(...)`) isn't
# unique by itself -- confirmed the hard way: this project's own
# incremental_forward_matches_single_pass_forward test (above this one
# in the file) has the exact same line, and a plain first-occurrence
# str.replace() patched *that* test instead, silently -- it still
# passed (its own assertions are unrelated to the file write), so
# nothing looked wrong until the expected file never appeared. Anchors
# on this test's own unique #[ignore] placeholder text first, then
# only looks for the marker *after* that point in the file.
python3 <<PYEOF
path = "src/arch/gpt_oss.rs"
with open(path) as f:
    src = f.read()

anchor = "loads a full real model and needs reference_logits.py's real output filled in -- see this test's own doc comment"
anchor_idx = src.find(anchor)
assert anchor_idx != -1, "expected logits_match_real_transformers_reference's own #[ignore] placeholder text not found -- has it already been filled in?"

marker = 'let toks: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();'
marker_idx = src.find(marker, anchor_idx)
assert marker_idx != -1, "expected marker line not found after logits_match_real_transformers_reference's own anchor"

write_call = 'std::fs::write("$TOKEN_IDS_FILE", format!("{:?}", toks)).expect("write token ids");'
insert_at = marker_idx + len(marker)
patched = src[:insert_at] + '\n        ' + write_call + src[insert_at:]
with open(path, "w") as f:
    f.write(patched)
PYEOF

# Fully-qualified with --exact: a plain substring match would also
# catch every other arch module's own identically-named test (llama,
# qwen2, qwen3, gemma, and model.rs's shared fixture) -- one of which
# (model.rs's) has no "skip if the checkpoint is absent" guard and
# fails outright on a pod that never fetched models/distilgpt2,
# confirmed the hard way when this script's own first real run picked
# all of them up and failed on that unrelated one.
cargo test --release -- --ignored --test-threads=1 arch::gpt_oss::tests::logits_match_real_transformers_reference --exact --nocapture 2>&1 | tee -a "$RESULT_FILE"
git checkout --quiet -- src/arch/gpt_oss.rs

if [ ! -s "$TOKEN_IDS_FILE" ]; then
  echo "== FATAL: $TOKEN_IDS_FILE was never written -- load_real_model() likely returned None (checkpoint not found at the expected relative path) ==" | tee -a "$RESULT_FILE"
  echo "== RESULT_MARKER exit=1 ==" | tee -a "$RESULT_FILE"
  exit 1
fi
TOKEN_IDS="$(tr -d '[] ' < "$TOKEN_IDS_FILE")"
echo "== Extracted token ids: $TOKEN_IDS ==" | tee -a "$RESULT_FILE"
if [ -z "$TOKEN_IDS" ]; then
  echo "== FATAL: could not parse token ids from $TOKEN_IDS_FILE ==" | tee -a "$RESULT_FILE"
  echo "== RESULT_MARKER exit=1 ==" | tee -a "$RESULT_FILE"
  exit 1
fi
export TOKEN_IDS

echo "== Step 2: installing torch + transformers (CPU, for scripts/reference_logits.py) ==" | tee -a "$RESULT_FILE"
pip3 install --quiet --break-system-packages torch transformers 2>&1 | tail -20 | tee -a "$RESULT_FILE" || \
  pip3 install --quiet torch transformers 2>&1 | tail -20 | tee -a "$RESULT_FILE"

echo "== Step 3: computing real transformers reference logits (this loads ~84GB of f32 weights -- expect a while) ==" | tee -a "$RESULT_FILE"
python3 scripts/reference_logits.py --model-dir "$MODEL_DIR" --token-ids "$TOKEN_IDS" --top-k 8 2>&1 | tee "$HOME/quern-gpt-oss-reflogits-values.log" | tee -a "$RESULT_FILE"

echo "== Step 4: filling the real values into src/arch/gpt_oss.rs's test ==" | tee -a "$RESULT_FILE"
grep -E '^\([0-9]+, [0-9.-]+\),$' "$HOME/quern-gpt-oss-reflogits-values.log" > "$HOME/quern-gpt-oss-reflogits-lines.txt"
cat "$HOME/quern-gpt-oss-reflogits-lines.txt" | tee -a "$RESULT_FILE"
export REFERENCE_LINES_FILE="$HOME/quern-gpt-oss-reflogits-lines.txt"

python3 <<'PYEOF'
import os

token_ids = os.environ["TOKEN_IDS"]
with open(os.environ["REFERENCE_LINES_FILE"]) as f:
    reference_lines = [line.strip() for line in f if line.strip()]
reference_literal = " ".join(reference_lines)

path = "src/arch/gpt_oss.rs"
with open(path) as f:
    src = f.read()

old_body = '''    #[test]
    #[ignore = "loads a full real model and needs reference_logits.py's real output filled in -- see this test's own doc comment"]
    fn logits_match_real_transformers_reference() {
        let Some((model, bpe)) = load_real_model() else { return };
        let toks: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        let mut cache = model.new_cache();
        let logits = model.forward(&toks, 0, &mut cache);
        assert_eq!(logits.len(), model.cfg.vocab);
    }'''
assert old_body in src, "expected test body not found verbatim -- check for drift since this script was written"

backtick = chr(96)
ignore_reason = "loads a full real model -- run via " + backtick + "cargo test -- --ignored --test-threads=1" + backtick + ", see README's Testing section"
new_body = '''    #[test]
    #[ignore = "''' + ignore_reason + '''"]
    fn logits_match_real_transformers_reference() {
        let Some((model, bpe)) = load_real_model() else { return };
        let toks: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        let mut cache = model.new_cache();
        let logits = model.forward(&toks, 0, &mut cache);

        let reference: &[(usize, f32)] = &[''' + reference_literal + '''];
        let argmax = (0..logits.len()).max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap()).unwrap();
        assert_eq!(argmax, reference[0].0, "argmax token id differs from the real reference implementation's");
        for &(id, expected) in reference {
            assert!((logits[id] - expected).abs() < 1e-2, "token {id}: quern={} reference={expected}", logits[id]);
        }
    }'''

src = src.replace(old_body, new_body, 1)
with open(path, "w") as f:
    f.write(src)
print(f"token ids used: {token_ids}")
PYEOF

echo "== Step 5: rebuilding and verifying the filled-in test actually passes ==" | tee -a "$RESULT_FILE"
cargo build --release 2>&1 | tail -20 | tee -a "$RESULT_FILE"
cargo test --release -- --ignored --test-threads=1 arch::gpt_oss::tests::logits_match_real_transformers_reference --exact 2>&1 | tee -a "$RESULT_FILE"

echo "== Step 6: saving the diff to bring home ==" | tee -a "$RESULT_FILE"
git diff -- src/arch/gpt_oss.rs > "$HOME/quern-gpt-oss-reflogits.patch"
cat "$HOME/quern-gpt-oss-reflogits.patch" | tee -a "$RESULT_FILE"

echo "== RESULT_MARKER exit=0 ==" | tee -a "$RESULT_FILE"
