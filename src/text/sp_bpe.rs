//! SentencePiece-style BPE tokenizer, as shipped in the HF "fast tokenizer"
//! `tokenizer.json` format used by Gemma (and other SentencePiece-based
//! models). Loaded from that file's `model.vocab`/`model.merges` fields --
//! plain JSON (parsed with the same hand-written `json.rs` used elsewhere
//! for `config.json`/`vocab.json`), not the raw SentencePiece protobuf
//! `.model` file, which HF's own conversion already turned into this
//! simpler format.
//!
//! Three differences from `bpe.rs`'s GPT-2 byte-level BPE, each verified
//! against the real `google/gemma-2b` tokenizer.json and the reference
//! `tokenizers` library (not guessed -- see issue #2):
//!
//! - **Normalization**: every literal space character becomes the
//!   "metaspace" character '▁' (U+2581, [`METASPACE`]). Nothing else is
//!   normalized: no NFKC, no case folding, and no dummy leading space
//!   before the very first word (confirmed: encoding "Hello world" keeps
//!   "Hello" bare, with no leading '▁', while "world" -- preceded by an
//!   actual space in the input -- gets one).
//! - **No pre-tokenizer**: the whole normalized string is one sequence for
//!   BPE merging, not split into GPT-2-style word chunks first.
//! - **Byte fallback**: a character with no single-character vocab entry
//!   of its own is decomposed into its UTF-8 bytes, each looked up as a
//!   `"<0xXX>"` piece, instead of -- as GPT-2's byte-to-unicode remap
//!   guarantees -- every possible byte always having a vocab entry by
//!   construction. At this tokenizer's 256k vocab size byte fallback is
//!   rare (confirmed to trigger only on genuinely obscure codepoints, e.g.
//!   outside the Basic Multilingual Plane), but still needed for
//!   correctness on arbitrary input.
//!
//! `encode` always prepends `<bos>` (its id is read from the vocab, not
//! hardcoded), matching the default behavior of Gemma's own reference
//! tokenizer wrapper (`bos=True`) -- this tokenizer is for feeding a
//! decoder-only model, not for round-tripping text, so there's no
//! opt-out.

use crate::json::{self, Value};
use std::collections::HashMap;
use std::fs;

const METASPACE: char = '\u{2581}';

pub struct SentencePieceBpe {
    encoder: HashMap<String, u32>,
    decoder: HashMap<u32, String>,
    merges: HashMap<(String, String), u32>,
    bos_id: u32,
}

impl SentencePieceBpe {
    pub fn load(tokenizer_json_path: &str) -> Result<SentencePieceBpe, String> {
        let src = fs::read_to_string(tokenizer_json_path).map_err(|e| format!("{tokenizer_json_path}: {e}"))?;
        let root = json::parse(&src)?;
        let err = || format!("{tokenizer_json_path}: formato inatteso");
        let model = root.get("model").ok_or_else(err)?;
        let vocab_obj = model.get("vocab").and_then(Value::as_obj).ok_or_else(err)?;

        let mut encoder = HashMap::with_capacity(vocab_obj.len());
        let mut decoder = HashMap::with_capacity(vocab_obj.len());
        for (piece, id_v) in vocab_obj {
            let id = id_v.as_usize().ok_or_else(err)? as u32;
            encoder.insert(piece.clone(), id);
            decoder.insert(id, piece.clone());
        }

        let merges_arr = model.get("merges").and_then(Value::as_arr).ok_or_else(err)?;
        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, m) in merges_arr.iter().enumerate() {
            let s = m.as_str().ok_or_else(err)?;
            let (a, b) = s.split_once(' ').ok_or_else(err)?;
            merges.insert((a.to_string(), b.to_string()), rank as u32);
        }

        let bos_id = *encoder.get("<bos>").ok_or_else(|| format!("{tokenizer_json_path}: '<bos>' assente dal vocabolario"))?;

        Ok(SentencePieceBpe { encoder, decoder, merges, bos_id })
    }

    /// Decomposes one character with no vocab entry of its own into its
    /// UTF-8 bytes, each as a `"<0xXX>"` piece -- the byte-fallback path
    /// (see module docs). A byte without its own fallback piece is simply
    /// dropped: the one real gap found in `google/gemma-2b`'s vocab
    /// (`<0x09>`, byte 0x09) can never actually be reached, since the
    /// literal tab character that byte alone would represent already has
    /// its own direct vocab entry -- byte fallback for 0x09 would only
    /// fire if it didn't.
    fn byte_fallback_pieces(c: char) -> Vec<String> {
        let mut buf = [0u8; 4];
        c.encode_utf8(&mut buf).as_bytes().iter().map(|b| format!("<0x{b:02X}>")).collect()
    }

    /// Encodes `text` into token ids, with `<bos>` prepended (see module
    /// docs). Byte-pair merging is the same merge-by-rank loop as GPT-2's
    /// (`bpe.rs`), just over a different initial symbol sequence: one
    /// per character after metaspace normalization, falling back to
    /// per-byte pieces for a character with no vocab entry of its own.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut symbols: Vec<String> = Vec::new();
        for c in text.chars() {
            let c = if c == ' ' { METASPACE } else { c };
            let s = c.to_string();
            if self.encoder.contains_key(&s) {
                symbols.push(s);
            } else {
                symbols.extend(Self::byte_fallback_pieces(c));
            }
        }

        loop {
            let best = (0..symbols.len().saturating_sub(1))
                .filter_map(|i| self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())).map(|&rank| (i, rank)))
                .min_by_key(|&(_, rank)| rank);
            let Some((i, _)) = best else { break };
            let merged = format!("{}{}", symbols[i], symbols[i + 1]);
            symbols.splice(i..=i + 1, [merged]);
        }

        let mut ids = Vec::with_capacity(symbols.len() + 1);
        ids.push(self.bos_id);
        ids.extend(symbols.iter().filter_map(|s| self.encoder.get(s).copied()));
        ids
    }

    /// Appends one byte-fallback piece's single byte, or a normal piece's
    /// metaspace-restored UTF-8 bytes, to `pending` -- shared by
    /// `decode_token_streaming` for every token it decodes.
    fn push_piece_bytes(piece: &str, pending: &mut Vec<u8>) {
        if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                pending.push(b);
                return;
            }
        }
        for c in piece.chars() {
            let c = if c == METASPACE { ' ' } else { c };
            let mut buf = [0u8; 4];
            pending.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
        }
    }

    /// Decodes one more token for streaming output, same incomplete-vs-
    /// invalid-UTF-8 handling as `Bpe::decode_token_streaming` (see its
    /// doc comment): needed here too, since a byte-fallback piece emits a
    /// single raw byte that may need one or more further tokens before it
    /// forms a complete character.
    pub fn decode_token_streaming(&self, id: u32, pending: &mut Vec<u8>) -> String {
        if let Some(piece) = self.decoder.get(&id) {
            Self::push_piece_bytes(piece, pending);
        }
        let flush_to = match std::str::from_utf8(pending) {
            Ok(_) => pending.len(),
            Err(e) => e.valid_up_to() + e.error_len().unwrap_or(0),
        };
        let out = String::from_utf8_lossy(&pending[..flush_to]).into_owned();
        pending.drain(..flush_to);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requires `models/gemma-2b/tokenizer.json` (gated on Hugging Face,
    /// not committed to the repo -- see the README's model-download
    /// section): skips with a clear message instead of failing when it's
    /// not present, since unlike `distilgpt2` this one can't be fetched
    /// without the user's own accepted license + token.
    fn load_real_tokenizer() -> Option<SentencePieceBpe> {
        match SentencePieceBpe::load("models/gemma-2b/tokenizer.json") {
            Ok(t) => Some(t),
            Err(_) => {
                eprintln!("skipping: models/gemma-2b/tokenizer.json not present (gated model, needs a Hugging Face token)");
                None
            }
        }
    }

    fn assert_roundtrip(t: &SentencePieceBpe, text: &str, expected_ids_after_bos: &[u32]) {
        let ids = t.encode(text);
        assert_eq!(ids[0], t.bos_id, "encode must prepend <bos>");
        assert_eq!(&ids[1..], expected_ids_after_bos, "unexpected token ids for {text:?}");
        let mut pending = Vec::new();
        let decoded: String = ids[1..].iter().map(|&id| t.decode_token_streaming(id, &mut pending)).collect();
        assert!(pending.is_empty(), "leftover undecoded bytes for {text:?}");
        assert_eq!(decoded, text, "round trip mismatch for {text:?}");
    }

    /// Expected ids below come from the real `google/gemma-2b`
    /// `tokenizer.json`, cross-checked against the independent `tokenizers`
    /// Python library (not derived from this file's own implementation) --
    /// see issue #2's investigation notes.
    #[test]
    fn encode_matches_known_gemma_ids_and_round_trips() {
        let Some(t) = load_real_tokenizer() else { return };
        assert_roundtrip(&t, "Hello world", &[4521, 2134]);
        assert_roundtrip(&t, "The quick brown fox", &[651, 4320, 8426, 25341]);
        assert_roundtrip(&t, "你好世界", &[87139, 9979]);
        assert_roundtrip(&t, "a", &[235250]);
        assert_roundtrip(&t, "", &[]);
        assert_roundtrip(&t, "Hello \u{1F44B} world \u{1F389}", &[4521, 169692, 2134, 160588]);
        assert_roundtrip(&t, "  multiple   spaces  ", &[139, 38571, 140, 46633, 139]);
        assert_roundtrip(&t, "line1\nline2", &[703, 235274, 108, 703, 235284]);
    }

    /// Supplementary-plane characters with no single-character vocab entry
    /// (e.g. Linear B, outside the Basic Multilingual Plane) decompose into
    /// one `"<0xXX>"` piece per UTF-8 byte -- verified against the real
    /// tokenizer to actually trigger byte fallback, not a synthetic case.
    #[test]
    fn encode_falls_back_to_bytes_for_unseen_characters() {
        let Some(t) = load_real_tokenizer() else { return };
        assert_roundtrip(&t, "\u{10001}", &[457, 361, 345, 346]);
    }
}
