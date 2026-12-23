//! GPT-2 byte-level BPE tokenizer (the same one used by GPT-2/DistilGPT-2/GPT-Neo
//! on Hugging Face): maps every byte to a printable unicode character, then
//! applies the learned merges in priority order. No external dependency (no
//! regex crate: pre-tokenization is hand-written using the unicode
//! classifications already in std's `char`).

use crate::json;
use std::collections::HashMap;
use std::fs;

pub struct Bpe {
    encoder: HashMap<String, u32>,
    decoder: HashMap<u32, String>,
    merges: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

/// GPT-2's "classic" byte->unicode map: bytes that are already printable
/// (letters, ASCII punctuation, extended Latin-1 without the controls) stay
/// as themselves; the rest (mostly control bytes) get remapped to the first
/// free code points beyond 255, so every byte always has a distinct
/// character and the BPE can work on "normal" strings instead of raw bytes.
fn byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1u32..=0xACu32)
        .chain(0xAEu32..=0xFFu32)
        .collect();
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        table[b as usize] = char::from_u32(c).expect("invalid byte->unicode map");
    }
    table
}

impl Bpe {
    pub fn load(vocab_path: &str, merges_path: &str) -> Result<Bpe, String> {
        let vocab_src = fs::read_to_string(vocab_path).map_err(|e| format!("{vocab_path}: {e}"))?;
        let vocab = json::parse(&vocab_src)?;
        let vocab_obj = vocab.as_obj().ok_or_else(|| format!("{vocab_path}: atteso un oggetto JSON"))?;

        let mut encoder = HashMap::with_capacity(vocab_obj.len());
        let mut decoder = HashMap::with_capacity(vocab_obj.len());
        for (tok, id) in vocab_obj {
            let id = id.as_usize().ok_or_else(|| format!("{vocab_path}: id non numerico per '{tok}'"))? as u32;
            encoder.insert(tok.clone(), id);
            decoder.insert(id, tok.clone());
        }

        let merges_src = fs::read_to_string(merges_path).map_err(|e| format!("{merges_path}: {e}"))?;
        let mut merges = HashMap::new();
        let mut rank = 0usize;
        for line in merges_src.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue; // blank line or "#version: ..." header
            }
            let mut parts = line.split(' ');
            let a = parts.next().ok_or_else(|| format!("{merges_path}: riga merge malformata: '{line}'"))?;
            let b = parts.next().ok_or_else(|| format!("{merges_path}: riga merge malformata: '{line}'"))?;
            merges.insert((a.to_string(), b.to_string()), rank);
            rank += 1;
        }

        let byte_encoder = byte_to_unicode();
        let byte_decoder = byte_encoder.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();

        Ok(Bpe { encoder, decoder, merges, byte_encoder, byte_decoder })
    }

    /// Splits text into "pre-tokens" equivalent to GPT-2's reference regex
    /// (English contractions, words, numbers, punctuation, whitespace),
    /// without a regex crate: walks the characters classifying them with the
    /// unicode functions already provided by std's `char`.
    fn pretokenize(text: &str) -> Vec<String> {
        const SUFFIXES: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            if chars[i] == '\'' {
                let rest: String = chars[i..].iter().collect();
                if let Some(suf) = SUFFIXES.iter().find(|s| rest.starts_with(*s)) {
                    out.push((*suf).to_string());
                    i += suf.chars().count();
                    continue;
                }
            }
            let start = i;
            let has_leading_space = chars[i] == ' ';
            let j0 = if has_leading_space { i + 1 } else { i };
            if j0 < n && chars[j0].is_alphabetic() {
                let mut j = j0 + 1;
                while j < n && chars[j].is_alphabetic() {
                    j += 1;
                }
                out.push(chars[start..j].iter().collect());
                i = j;
                continue;
            }
            if j0 < n && chars[j0].is_numeric() {
                let mut j = j0 + 1;
                while j < n && chars[j].is_numeric() {
                    j += 1;
                }
                out.push(chars[start..j].iter().collect());
                i = j;
                continue;
            }
            if j0 < n && !chars[j0].is_whitespace() {
                let mut j = j0 + 1;
                while j < n && !chars[j].is_whitespace() && !chars[j].is_alphabetic() && !chars[j].is_numeric() {
                    j += 1;
                }
                out.push(chars[start..j].iter().collect());
                i = j;
                continue;
            }
            // run of whitespace: the last character stays as the "leading"
            // space of the next pre-token (reproduces \s+(?!\S) followed by
            // " ?\p{L}+"/...).
            if chars[i].is_whitespace() {
                let mut j = i;
                while j < n && chars[j].is_whitespace() {
                    j += 1;
                }
                if j > i + 1 {
                    out.push(chars[i..j - 1].iter().collect());
                    i = j - 1;
                } else {
                    out.push(chars[i..j].iter().collect());
                    i = j;
                }
                continue;
            }
            out.push(chars[i].to_string());
            i += 1;
        }
        out
    }

    /// Applies BPE merges to a pre-token already remapped byte->unicode,
    /// repeatedly merging the adjacent pair with the lowest rank until none
    /// is left to merge.
    fn bpe_merge(&self, symbols: Vec<String>) -> Vec<String> {
        let mut word = symbols;
        while word.len() > 1 {
            let mut best: Option<(usize, usize)> = None; // (rank, index)
            for idx in 0..word.len() - 1 {
                if let Some(&r) = self.merges.get(&(word[idx].clone(), word[idx + 1].clone())) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, idx));
                    }
                }
            }
            let Some((_, idx)) = best else { break };
            let merged = format!("{}{}", word[idx], word[idx + 1]);
            word.splice(idx..idx + 2, [merged]);
        }
        word
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for piece in Self::pretokenize(text) {
            let symbols: Vec<String> =
                piece.bytes().map(|b| self.byte_encoder[b as usize].to_string()).collect();
            for sym in self.bpe_merge(symbols) {
                match self.encoder.get(&sym) {
                    Some(&id) => ids.push(id),
                    // Shouldn't happen with a consistent vocab/merges (every
                    // base symbol is in the vocabulary): defensive
                    // byte-by-byte fallback on the symbol itself.
                    None => {
                        for c in sym.chars() {
                            if let Some(&id) = self.encoder.get(&c.to_string()) {
                                ids.push(id);
                            }
                        }
                    }
                }
            }
        }
        ids
    }

    /// Decodes one more token for streaming output: appends its raw bytes
    /// to `pending` and returns only the prefix that's now valid UTF-8,
    /// printable immediately. Needed because a single Unicode character's
    /// bytes can land in two (or more) consecutive BPE tokens -- decoding
    /// each token in isolation, the way `decode` does for a whole finished
    /// sequence, would see each fragment as invalid UTF-8 on its own and
    /// mangle it into disconnected replacement characters.
    ///
    /// A trailing incomplete multi-byte sequence is held back in `pending`
    /// for the next call to complete; bytes that are definitively invalid
    /// (not just incomplete -- `Utf8Error::error_len` is `Some`, which
    /// shouldn't normally happen with correct byte-decoder round-tripping,
    /// but isn't assumed away) are flushed lossily instead of buffered
    /// forever, since they will never become valid no matter how many more
    /// bytes arrive.
    pub fn decode_token_streaming(&self, id: u32, pending: &mut Vec<u8>) -> String {
        if let Some(tok) = self.decoder.get(&id) {
            for c in tok.chars() {
                if let Some(&b) = self.byte_decoder.get(&c) {
                    pending.push(b);
                }
            }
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

    #[test]
    fn byte_to_unicode_is_a_bijection() {
        let table = byte_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for &c in &table {
            assert!(seen.insert(c), "character {c:?} mapped from more than one byte");
        }
        assert_eq!(seen.len(), 256);
    }

    #[test]
    fn pretokenize_splits_contractions_words_and_punctuation() {
        assert_eq!(Bpe::pretokenize("don't"), vec!["don", "'t"]);
        assert_eq!(Bpe::pretokenize("He said hi."), vec!["He", " said", " hi", "."]);
        assert_eq!(Bpe::pretokenize("a  b"), vec!["a", " ", " b"]);
    }

    /// Requires `models/distilgpt2/{vocab.json,merges.txt}` (see
    /// `scripts/fetch_hf_model.py`): if the folder doesn't exist the test
    /// fails immediately with an I/O error, not silently.
    #[test]
    fn encode_matches_known_gpt2_ids() {
        let bpe = Bpe::load("models/distilgpt2/vocab.json", "models/distilgpt2/merges.txt").unwrap();
        assert_eq!(bpe.encode("Hello world"), vec![15496, 995]);
        let mut pending = Vec::new();
        let decoded: String = [15496u32, 995].iter().map(|&id| bpe.decode_token_streaming(id, &mut pending)).collect();
        assert_eq!(decoded, "Hello world");
    }

    /// Builds a minimal `Bpe` by hand (no vocab.json/merges.txt needed):
    /// `decode_token_streaming` only ever touches `decoder` and
    /// `byte_decoder`.
    fn tiny_bpe(decoder: HashMap<u32, String>) -> Bpe {
        let byte_encoder = byte_to_unicode();
        let byte_decoder: HashMap<char, u8> = byte_encoder.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Bpe { encoder: HashMap::new(), decoder, merges: HashMap::new(), byte_encoder, byte_decoder }
    }

    #[test]
    fn decode_token_streaming_emits_ascii_immediately() {
        let byte_encoder = byte_to_unicode();
        let mut decoder = HashMap::new();
        decoder.insert(1u32, byte_encoder[b'a' as usize].to_string());
        let bpe = tiny_bpe(decoder);

        let mut pending = Vec::new();
        assert_eq!(bpe.decode_token_streaming(1, &mut pending), "a");
        assert!(pending.is_empty());
    }

    #[test]
    fn decode_token_streaming_holds_back_a_split_multibyte_char() {
        let byte_encoder = byte_to_unicode();
        // "é" is the two UTF-8 bytes 0xC3 0xA9. A real BPE vocab could
        // easily split these across two consecutive tokens; model that
        // here with one byte per token id.
        let mut decoder = HashMap::new();
        decoder.insert(1u32, byte_encoder[0xC3].to_string());
        decoder.insert(2u32, byte_encoder[0xA9].to_string());
        let bpe = tiny_bpe(decoder);

        let mut pending = Vec::new();
        let first = bpe.decode_token_streaming(1, &mut pending);
        assert_eq!(first, "", "a lone leading byte of a multi-byte char is incomplete UTF-8, nothing should print yet");
        assert_eq!(pending, vec![0xC3]);

        let second = bpe.decode_token_streaming(2, &mut pending);
        assert_eq!(second, "é", "the second token completes the character and it should print now, whole");
        assert!(pending.is_empty());
    }

    #[test]
    fn decode_token_streaming_accumulates_to_the_full_string_on_real_model() {
        let bpe = Bpe::load("models/distilgpt2/vocab.json", "models/distilgpt2/merges.txt").unwrap();
        let ids = [15496u32, 995];
        let mut pending = Vec::new();
        let streamed: String = ids.iter().map(|&id| bpe.decode_token_streaming(id, &mut pending)).collect();
        assert!(pending.is_empty());
        assert_eq!(streamed, "Hello world");
    }
}
