//! Byte-level BPE tokenizer: maps every byte to a printable unicode
//! character, then applies the learned merges in priority order.
//! Pre-tokenization is hand-written using the unicode classifications
//! already in std's `char` for every family except gpt-oss, whose real
//! pattern needs a negative lookahead `char` alone can't express (see
//! `pretokenize_gpt_oss`'s own doc comment). Shared by four families
//! that all use this same byte-remapping scheme but split words
//! differently before merging, and differ in where the vocab/merges
//! come from and whether a token is prepended: GPT-2/DistilGPT-2/GPT-Neo
//! (`load`/`pretokenize`, reading `vocab.json` + `merges.txt`), Qwen2
//! (`load_qwen2`/`pretokenize_qwen2`, same two files, verified against
//! Qwen2.5-0.5B's real `tokenizer.json` pre-tokenizer regex, which is not
//! GPT-2's), Llama 3 (`load_llama3`/`pretokenize_llama3`, verified
//! against Llama-3.2-1B's real `tokenizer.json` -- vocab/merges embedded
//! in that one file instead of separate `vocab.json`/`merges.txt`, which
//! Llama 3 doesn't publish, plus an always-prepended `<|begin_of_text|>`),
//! and gpt-oss (`load_gpt_oss`/`pretokenize_gpt_oss`, verified against
//! the real `openai/gpt-oss-20b` `tokenizer.json` -- embedded vocab/merges
//! like Llama 3's, but no auto-prepended token, and the one pretokenizer
//! in this file that uses `fancy_regex` directly instead of hand-walking
//! characters, since its real pattern needs a negative lookahead).
//! Everything else -- the byte<->unicode table, the merge loop, encode/
//! decode -- is identical between all four and lives here once. `encode`
//! also special-cases any literal "added token" substring (e.g. ChatML's
//! `<|im_start|>`/`<|im_end|>`, Llama 3's `<|eot_id|>`) before BPE-ing the
//! text around it, same as every real tokenizer -- needed for #54's chat
//! templates (`chat.rs`), whose rendered output is built out of exactly
//! these strings.

use crate::json;
use std::collections::HashMap;
use std::fs;

pub struct Bpe {
    encoder: HashMap<String, u32>,
    decoder: HashMap<u32, String>,
    merges: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pretokenize_fn: fn(&str) -> Vec<String>,
    /// `Some(id)` when every `encode` call must prepend this token (Llama
    /// 3's `<|begin_of_text|>`, verified from its real `tokenizer.json`'s
    /// `post_processor`: a `TemplateProcessing` that always inserts it at
    /// the start, like Gemma's own `<bos>` handling in `sp_bpe.rs`).
    /// `None` for GPT-2/Qwen2 (verified: both have a plain `ByteLevel`
    /// post-processor, no `TemplateProcessing`).
    bos_id: Option<u32>,
    /// Every entry from `tokenizer.json`'s top-level `added_tokens` array
    /// (content string -> id), e.g. ChatML's `<|im_start|>`/`<|im_end|>` for
    /// Qwen2/Qwen3 or Llama 3's `<|eot_id|>`/`<|start_header_id|>`: `encode`
    /// scans for these as literal substrings of the input text before
    /// running BPE on what's left, the same "added token" splitting every
    /// real tokenizer does -- needed for #54's chat templates, whose
    /// rendered output is full of these tokens' literal text, but also
    /// correct for any plain-text prompt that happens to contain one.
    /// Empty for GPT-2 (`load`), which never reads `tokenizer.json`.
    added: Vec<(String, u32)>,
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
    for (b, c) in bs.into_iter().zip(cs) {
        table[b as usize] = char::from_u32(c).expect("invalid byte->unicode map");
    }
    table
}

impl Bpe {
    pub fn load(vocab_path: &str, merges_path: &str) -> Result<Bpe, String> {
        Self::load_with(vocab_path, merges_path, Self::pretokenize)
    }

    /// Same `vocab.json` + `merges.txt` scheme, but pre-tokenized the way
    /// Qwen2 actually does it -- see `pretokenize_qwen2`'s doc comment for
    /// how that differs from GPT-2's own splitting rules. Also reads
    /// `tokenizer.json` (already downloaded for every Qwen2/Qwen3 repo,
    /// just unused here before #54) for its `added_tokens` array: ChatML's
    /// `<|im_start|>`/`<|im_end|>` and friends live only there, not in
    /// `vocab.json` (confirmed: absent from `Qwen3-0.6B`'s real
    /// `vocab.json`, which has exactly `vocab_size - added_tokens.len()`
    /// entries).
    pub fn load_qwen2(vocab_path: &str, merges_path: &str, tokenizer_json_path: &str) -> Result<Bpe, String> {
        let mut bpe = Self::load_with(vocab_path, merges_path, Self::pretokenize_qwen2)?;
        let src = fs::read_to_string(tokenizer_json_path).map_err(|e| format!("{tokenizer_json_path}: {e}"))?;
        let root = json::parse(&src)?;
        bpe.merge_added_tokens(&root, tokenizer_json_path)?;
        Ok(bpe)
    }

    /// Parses `tokenizer.json`'s top-level `added_tokens` array and merges
    /// every entry into `encoder`/`decoder` (so `decode` never silently
    /// drops one if actually generated) and `added` (for `encode`'s
    /// literal-substring splitting, see its field doc comment).
    fn merge_added_tokens(&mut self, root: &json::Value, tokenizer_json_path: &str) -> Result<(), String> {
        let added = root.get("added_tokens").and_then(json::Value::as_arr).ok_or_else(|| format!("{tokenizer_json_path}: 'added_tokens' mancante"))?;
        for tok in added {
            let id = tok.get("id").and_then(json::Value::as_usize).ok_or_else(|| format!("{tokenizer_json_path}: 'added_tokens[].id' mancante o non numerico"))? as u32;
            let content = tok.get("content").and_then(json::Value::as_str).ok_or_else(|| format!("{tokenizer_json_path}: 'added_tokens[].content' mancante"))?;
            self.encoder.insert(content.to_string(), id);
            self.decoder.insert(id, content.to_string());
            self.added.push((content.to_string(), id));
        }
        Ok(())
    }

    fn load_with(vocab_path: &str, merges_path: &str, pretokenize_fn: fn(&str) -> Vec<String>) -> Result<Bpe, String> {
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

        Ok(Bpe { encoder, decoder, merges, byte_encoder, byte_decoder, pretokenize_fn, bos_id: None, added: Vec::new() })
    }

    /// Llama 3's tokenizer: byte-level BPE like GPT-2/Qwen2, but published
    /// as one `tokenizer.json` (`model.vocab`/`model.merges`, same
    /// string-pair-per-line format as `merges.txt`, just embedded) instead
    /// of separate `vocab.json`/`merges.txt` files -- verified against
    /// Llama-3.2-1B's real `tokenizer.json`, where those two files are
    /// absent (404 on download) and this is the only place the mapping
    /// exists. `model.vocab` alone is 128000 entries, short of the
    /// `config.json` `vocab_size` of 128256: the remaining 256 are
    /// `added_tokens` (special tokens like `<|begin_of_text|>`,
    /// `<|end_of_text|>`, `<|eot_id|>`), merged in here too so `decode`
    /// doesn't silently drop one if it's ever actually generated.
    pub fn load_llama3(tokenizer_json_path: &str) -> Result<Bpe, String> {
        let src = fs::read_to_string(tokenizer_json_path).map_err(|e| format!("{tokenizer_json_path}: {e}"))?;
        let root = json::parse(&src)?;
        let model = root.get("model").ok_or_else(|| format!("{tokenizer_json_path}: campo 'model' mancante"))?;
        let vocab_obj = model.get("vocab").and_then(json::Value::as_obj).ok_or_else(|| format!("{tokenizer_json_path}: 'model.vocab' mancante o non un oggetto"))?;

        let mut encoder = HashMap::with_capacity(vocab_obj.len());
        let mut decoder = HashMap::with_capacity(vocab_obj.len());
        for (tok, id) in vocab_obj {
            let id = id.as_usize().ok_or_else(|| format!("{tokenizer_json_path}: id non numerico per '{tok}'"))? as u32;
            encoder.insert(tok.clone(), id);
            decoder.insert(id, tok.clone());
        }

        let merges_arr = model.get("merges").and_then(json::Value::as_arr).ok_or_else(|| format!("{tokenizer_json_path}: 'model.merges' mancante o non un array"))?;
        let mut merges = HashMap::new();
        for (rank, line) in merges_arr.iter().enumerate() {
            let line = line.as_str().ok_or_else(|| format!("{tokenizer_json_path}: voce di merge non stringa"))?;
            let mut parts = line.split(' ');
            let a = parts.next().ok_or_else(|| format!("{tokenizer_json_path}: riga merge malformata: '{line}'"))?;
            let b = parts.next().ok_or_else(|| format!("{tokenizer_json_path}: riga merge malformata: '{line}'"))?;
            merges.insert((a.to_string(), b.to_string()), rank);
        }

        let added_arr = root.get("added_tokens").and_then(json::Value::as_arr).ok_or_else(|| format!("{tokenizer_json_path}: 'added_tokens' mancante"))?;
        let mut bos_id = None;
        let mut added = Vec::new();
        for tok in added_arr {
            let id = tok.get("id").and_then(json::Value::as_usize).ok_or_else(|| format!("{tokenizer_json_path}: 'added_tokens[].id' mancante o non numerico"))? as u32;
            let content = tok.get("content").and_then(json::Value::as_str).ok_or_else(|| format!("{tokenizer_json_path}: 'added_tokens[].content' mancante"))?;
            encoder.insert(content.to_string(), id);
            decoder.insert(id, content.to_string());
            added.push((content.to_string(), id));
            if content == "<|begin_of_text|>" {
                bos_id = Some(id);
            }
        }
        let bos_id = bos_id.ok_or_else(|| format!("{tokenizer_json_path}: '<|begin_of_text|>' assente da 'added_tokens'"))?;

        let byte_encoder = byte_to_unicode();
        let byte_decoder = byte_encoder.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();

        Ok(Bpe { encoder, decoder, merges, byte_encoder, byte_decoder, pretokenize_fn: Self::pretokenize_llama3, bos_id: Some(bos_id), added })
    }

    /// gpt-oss's tokenizer: byte-level BPE like Llama 3's (vocab/merges
    /// embedded in one `tokenizer.json`, no separate `vocab.json`/
    /// `merges.txt` -- confirmed absent from the real
    /// `openai/gpt-oss-20b` repo's file list), but two real differences,
    /// both verified by fetching the real file directly rather than
    /// assumed from family resemblance to Llama 3:
    /// - `model.merges` is an array of `[left, right]` 2-element arrays
    ///   (the newer `tokenizers` library serialization), not Llama 3's
    ///   array of `"left right"` strings -- `load_llama3`'s own parsing
    ///   would fail outright on this file (`as_str()` on an array entry
    ///   returns `None`).
    /// - `post_processor.type` is `"ByteLevel"`, not Llama 3's
    ///   `TemplateProcessing` -- no token is ever auto-prepended
    ///   (`bos_id: None`, same posture as `load_qwen2`), even though a
    ///   `<|startoftext|>` added token exists in the vocab: it's for the
    ///   chat template to insert where it wants, not for every `encode`
    ///   call to assume.
    pub fn load_gpt_oss(tokenizer_json_path: &str) -> Result<Bpe, String> {
        let src = fs::read_to_string(tokenizer_json_path).map_err(|e| format!("{tokenizer_json_path}: {e}"))?;
        let root = json::parse(&src)?;
        let model = root.get("model").ok_or_else(|| format!("{tokenizer_json_path}: campo 'model' mancante"))?;
        let vocab_obj = model.get("vocab").and_then(json::Value::as_obj).ok_or_else(|| format!("{tokenizer_json_path}: 'model.vocab' mancante o non un oggetto"))?;

        let mut encoder = HashMap::with_capacity(vocab_obj.len());
        let mut decoder = HashMap::with_capacity(vocab_obj.len());
        for (tok, id) in vocab_obj {
            let id = id.as_usize().ok_or_else(|| format!("{tokenizer_json_path}: id non numerico per '{tok}'"))? as u32;
            encoder.insert(tok.clone(), id);
            decoder.insert(id, tok.clone());
        }

        let merges_arr = model.get("merges").and_then(json::Value::as_arr).ok_or_else(|| format!("{tokenizer_json_path}: 'model.merges' mancante o non un array"))?;
        let mut merges = HashMap::new();
        for (rank, pair) in merges_arr.iter().enumerate() {
            let pair = pair.as_arr().filter(|p| p.len() == 2).ok_or_else(|| format!("{tokenizer_json_path}: voce di merge non una coppia [a, b]"))?;
            let a = pair[0].as_str().ok_or_else(|| format!("{tokenizer_json_path}: merge[{rank}][0] non stringa"))?;
            let b = pair[1].as_str().ok_or_else(|| format!("{tokenizer_json_path}: merge[{rank}][1] non stringa"))?;
            merges.insert((a.to_string(), b.to_string()), rank);
        }

        let added_arr = root.get("added_tokens").and_then(json::Value::as_arr).ok_or_else(|| format!("{tokenizer_json_path}: 'added_tokens' mancante"))?;
        let mut added = Vec::new();
        for tok in added_arr {
            let id = tok.get("id").and_then(json::Value::as_usize).ok_or_else(|| format!("{tokenizer_json_path}: 'added_tokens[].id' mancante o non numerico"))? as u32;
            let content = tok.get("content").and_then(json::Value::as_str).ok_or_else(|| format!("{tokenizer_json_path}: 'added_tokens[].content' mancante"))?;
            encoder.insert(content.to_string(), id);
            decoder.insert(id, content.to_string());
            added.push((content.to_string(), id));
        }

        let byte_encoder = byte_to_unicode();
        let byte_decoder = byte_encoder.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();

        Ok(Bpe { encoder, decoder, merges, byte_encoder, byte_decoder, pretokenize_fn: Self::pretokenize_gpt_oss, bos_id: None, added })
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
            // " ?\p{L}+"/...) -- *unless* the run reaches the end of the
            // text, in which case the whole run is consumed as one token:
            // `\s+(?!\S)` at end of input has nothing to violate the
            // negative lookahead, so it matches greedily in full (verified
            // against Python's `regex` module on this exact pattern).
            if chars[i].is_whitespace() {
                let mut j = i;
                while j < n && chars[j].is_whitespace() {
                    j += 1;
                }
                if j > i + 1 && j < n {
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

    /// Qwen2's pre-tokenizer regex (from its real `tokenizer.json`,
    /// verified, not assumed equal to GPT-2's): `(?i:'s|'t|'re|'ve|'m|'ll|
    /// 'd)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|
    /// \s*[\r\n]+|\s+(?!\S)|\s+`. Differs from GPT-2's `pretokenize` in
    /// ways that change token boundaries, not just cosmetics: any single
    /// character (not only a space) can lead into a run of letters, so
    /// e.g. "-worker" is one pre-token here, "-" + "worker" there; digits
    /// are split one at a time instead of grouped into a run; and
    /// newlines get their own explicit handling (`\s*[\r\n]+`) ahead of
    /// the generic whitespace branches.
    fn pretokenize_qwen2(text: &str) -> Vec<String> {
        const SUFFIXES: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            // (?i:'s|'t|'re|'ve|'m|'ll|'d): case-insensitive contraction
            // suffixes, tried first so they win over the letters-branch
            // below even though that one would often match the same span.
            if chars[i] == '\'' {
                let rest_lower: String = chars[i..].iter().collect::<String>().to_lowercase();
                if let Some(suf) = SUFFIXES.iter().find(|s| rest_lower.starts_with(*s)) {
                    let len = suf.chars().count();
                    out.push(chars[i..i + len].iter().collect());
                    i += len;
                    continue;
                }
            }
            // [^\r\n\p{L}\p{N}]?\p{L}+: at most one arbitrary non-letter/
            // digit/newline char, then one or more letters. Eligibility for
            // the leading slot excludes letters by construction, so it
            // never conflicts with matching a letter run directly.
            let eligible_lead = |c: char| c != '\r' && c != '\n' && !c.is_alphabetic() && !c.is_numeric();
            let lead_letters = if eligible_lead(chars[i]) { i + 1 } else { i };
            if lead_letters < n && chars[lead_letters].is_alphabetic() {
                let mut j = lead_letters + 1;
                while j < n && chars[j].is_alphabetic() {
                    j += 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            // \p{N}: exactly one digit -- unlike GPT-2, numbers are split
            // one character at a time, not grouped into a run.
            if chars[i].is_numeric() {
                out.push(chars[i].to_string());
                i += 1;
                continue;
            }
            // " ?[^\s\p{L}\p{N}]+[\r\n]*": at most one literal leading
            // space, then a run of symbol/punctuation characters, then any
            // trailing CR/LF run.
            let lead_punct = if chars[i] == ' ' { i + 1 } else { i };
            if lead_punct < n && !chars[lead_punct].is_whitespace() && !chars[lead_punct].is_alphabetic() && !chars[lead_punct].is_numeric() {
                let mut j = lead_punct + 1;
                while j < n && !chars[j].is_whitespace() && !chars[j].is_alphabetic() && !chars[j].is_numeric() {
                    j += 1;
                }
                while j < n && (chars[j] == '\r' || chars[j] == '\n') {
                    j += 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            if chars[i].is_whitespace() {
                let mut j = i;
                while j < n && chars[j].is_whitespace() {
                    j += 1;
                }
                // \s*[\r\n]+: if the run contains a newline, everything
                // through the last CR/LF in it is one token (any purely
                // non-newline whitespace trailing that stays for the next
                // iteration, handled by the branches below).
                if let Some(last_nl) = (i..j).rev().find(|&k| chars[k] == '\r' || chars[k] == '\n') {
                    out.push(chars[i..=last_nl].iter().collect());
                    i = last_nl + 1;
                    continue;
                }
                // \s+(?!\S) / \s+: no newline in the run -- same "last
                // character reserved as the next token's leading space,
                // unless the run reaches end of input" rule as GPT-2's own
                // whitespace handling (see its comment for why).
                if j > i + 1 && j < n {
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

    /// Llama 3's pre-tokenizer regex (from its real `tokenizer.json`,
    /// verified): `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|
    /// \p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
    /// Identical to `pretokenize_qwen2` in every branch except digits:
    /// Qwen2 splits them one at a time (`\p{N}`), Llama 3 greedily takes
    /// up to 3 consecutive digits per pre-token (`\p{N}{1,3}`, e.g.
    /// "12345" -> "123", "45" -- verified against Python's `regex` module
    /// on this exact pattern, since a `{1,3}` quantifier's greediness
    /// isn't obvious without checking).
    fn pretokenize_llama3(text: &str) -> Vec<String> {
        const SUFFIXES: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            if chars[i] == '\'' {
                let rest_lower: String = chars[i..].iter().collect::<String>().to_lowercase();
                if let Some(suf) = SUFFIXES.iter().find(|s| rest_lower.starts_with(*s)) {
                    let len = suf.chars().count();
                    out.push(chars[i..i + len].iter().collect());
                    i += len;
                    continue;
                }
            }
            let eligible_lead = |c: char| c != '\r' && c != '\n' && !c.is_alphabetic() && !c.is_numeric();
            let lead_letters = if eligible_lead(chars[i]) { i + 1 } else { i };
            if lead_letters < n && chars[lead_letters].is_alphabetic() {
                let mut j = lead_letters + 1;
                while j < n && chars[j].is_alphabetic() {
                    j += 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            // \p{N}{1,3}: up to 3 consecutive digits, greedily -- unlike
            // Qwen2's one-at-a-time splitting.
            if chars[i].is_numeric() {
                let mut j = i + 1;
                while j < n && j < i + 3 && chars[j].is_numeric() {
                    j += 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            let lead_punct = if chars[i] == ' ' { i + 1 } else { i };
            if lead_punct < n && !chars[lead_punct].is_whitespace() && !chars[lead_punct].is_alphabetic() && !chars[lead_punct].is_numeric() {
                let mut j = lead_punct + 1;
                while j < n && !chars[j].is_whitespace() && !chars[j].is_alphabetic() && !chars[j].is_numeric() {
                    j += 1;
                }
                while j < n && (chars[j] == '\r' || chars[j] == '\n') {
                    j += 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            if chars[i].is_whitespace() {
                let mut j = i;
                while j < n && chars[j].is_whitespace() {
                    j += 1;
                }
                if let Some(last_nl) = (i..j).rev().find(|&k| chars[k] == '\r' || chars[k] == '\n') {
                    out.push(chars[i..=last_nl].iter().collect());
                    i = last_nl + 1;
                    continue;
                }
                if j > i + 1 && j < n {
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

    /// gpt-oss's own pretokenizer regex -- confirmed by fetching the real
    /// `openai/gpt-oss-20b` `tokenizer.json`'s `pre_tokenizer.pretokenizers[0].pattern.Regex`
    /// directly (quoted verbatim below), not translated from GPT-2's/
    /// Qwen2's/Llama 3's own hand-rolled equivalents in this file: this is
    /// the "o200k"-style pattern (distinct from all three, in particular
    /// splitting a leading-uppercase-run differently from a
    /// leading-lowercase-run, which none of this file's other
    /// `is_alphabetic()`-only pretokenizers do) and it genuinely needs a
    /// negative lookahead (`(?!\S)`, in its last-but-one alternative) that
    /// Rust's non-backtracking `regex` crate cannot express at all --
    /// hence `fancy_regex` here specifically, rather than hand-walking
    /// characters the way every other `pretokenize_*` in this file does.
    fn gpt_oss_pretokenize_regex() -> &'static fancy_regex::Regex {
        static RE: std::sync::OnceLock<fancy_regex::Regex> = std::sync::OnceLock::new();
        RE.get_or_init(|| {
            fancy_regex::Regex::new(
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            )
            .expect("gpt-oss pretokenizer regex is a fixed, verified-valid pattern")
        })
    }

    /// The pretokenizer's own regex, applied with `find_iter` over the
    /// whole input: the alternation is exhaustive over every character
    /// (letters, digits, punctuation, whitespace, newlines all have their
    /// own branch), so every character always lands in exactly one match
    /// -- same "fully covers the input" contract every other
    /// `pretokenize_*` in this file has, just enforced by the regex engine
    /// itself here instead of a hand-written fallback arm.
    fn pretokenize_gpt_oss(text: &str) -> Vec<String> {
        Self::gpt_oss_pretokenize_regex()
            .find_iter(text)
            .map(|m| m.expect("pattern has no catastrophic-backtracking risk on real prompt text").as_str().to_string())
            .collect()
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
                    if best.is_none_or(|(br, _)| r < br) {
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
        if let Some(bos) = self.bos_id {
            ids.push(bos);
        }
        self.encode_pieces(text, &mut ids);
        ids
    }

    /// Same as `encode`, but never prepends `bos_id` -- for #54's chat
    /// templates, whose rendered text already contains the literal bos
    /// token string where the family's own template puts it (Llama 3's
    /// does, via `{{- bos_token }}`; ChatML's doesn't use one at all), so
    /// `encode`'s unconditional prepend would double it for Llama.
    pub fn encode_no_bos(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        self.encode_pieces(text, &mut ids);
        ids
    }

    /// Looks up a token's id by its exact literal text, e.g. `<|im_end|>`
    /// or `<|eot_id|>` -- used to resolve a chat template's `eos_token`
    /// (from `tokenizer_config.json`) to the id the generation loop should
    /// actually stop on, which isn't always `config.json`'s own
    /// `eos_token_id` (verified: Qwen3's happens to already match, but
    /// nothing guarantees that in general, and this is the correct source
    /// regardless).
    pub fn token_to_id(&self, text: &str) -> Option<u32> {
        self.encoder.get(text).copied()
    }

    /// Splits `text` on any literal occurrence of an `added` token (see its
    /// field doc comment) before running normal BPE on what's left between
    /// them -- the leftmost match wins, and the longest one at a tied
    /// position (irrelevant for the token sets loaded today, none of which
    /// prefix each other, but a real tokenizer's "added token" splitting
    /// always disambiguates that way, so this does too rather than depend
    /// on `added`'s insertion order).
    fn encode_pieces(&self, text: &str, ids: &mut Vec<u32>) {
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str, u32)> = None;
            for (tok, id) in &self.added {
                if let Some(pos) = rest.find(tok.as_str()) {
                    let better = match earliest {
                        None => true,
                        Some((epos, etok, _)) => pos < epos || (pos == epos && tok.len() > etok.len()),
                    };
                    if better {
                        earliest = Some((pos, tok.as_str(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, tok, id)) => {
                    if pos > 0 {
                        self.bpe_encode_chunk(&rest[..pos], ids);
                    }
                    ids.push(id);
                    rest = &rest[pos + tok.len()..];
                }
                None => {
                    self.bpe_encode_chunk(rest, ids);
                    break;
                }
            }
        }
    }

    fn bpe_encode_chunk(&self, text: &str, ids: &mut Vec<u32>) {
        for piece in (self.pretokenize_fn)(text) {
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

    #[test]
    fn pretokenize_consumes_a_trailing_whitespace_run_whole_at_end_of_text() {
        // \s+(?!\S) matches greedily in full when there's nothing after
        // the run to violate the negative lookahead -- unlike a run
        // followed by more text, where the last char is reserved as the
        // next token's leading space. Verified against Python's `regex`
        // module on GPT-2's exact pattern (`pat.findall("ab  ")` ==
        // `["ab", "  "]`, not `["ab", " ", " "]`). Found while adding
        // Qwen2's pretokenizer, which shares this same tail and had the
        // same bug -- no prior test exercised trailing whitespace.
        assert_eq!(Bpe::pretokenize("ab  "), vec!["ab", "  "]);
        assert_eq!(Bpe::pretokenize("ab "), vec!["ab", " "]);
        assert_eq!(Bpe::pretokenize("ab   cd"), vec!["ab", "  ", " cd"]);
    }

    #[test]
    fn pretokenize_qwen2_fuses_leading_punctuation_into_the_next_word() {
        // Unlike GPT-2's pretokenize, a single punctuation character right
        // before letters stays fused with them (any one non-letter/digit
        // char is an eligible "lead", not just a literal space).
        assert_eq!(Bpe::pretokenize_qwen2("co-worker"), vec!["co", "-worker"]);
        assert_eq!(Bpe::pretokenize_qwen2("e-mail"), vec!["e", "-mail"]);
    }

    #[test]
    fn pretokenize_qwen2_splits_digits_one_at_a_time() {
        assert_eq!(Bpe::pretokenize_qwen2("2024"), vec!["2", "0", "2", "4"]);
        assert_eq!(Bpe::pretokenize_qwen2(" 2024"), vec![" ", "2", "0", "2", "4"]);
    }

    #[test]
    fn pretokenize_qwen2_handles_contractions_case_insensitively() {
        assert_eq!(Bpe::pretokenize_qwen2("don't"), vec!["don", "'t"]);
        assert_eq!(Bpe::pretokenize_qwen2("DON'T"), vec!["DON", "'T"]);
    }

    #[test]
    fn pretokenize_qwen2_keeps_newlines_with_preceding_whitespace() {
        assert_eq!(Bpe::pretokenize_qwen2("a\n\nb"), vec!["a", "\n\n", "b"]);
        assert_eq!(Bpe::pretokenize_qwen2("a  \nb"), vec!["a", "  \n", "b"]);
    }

    #[test]
    fn pretokenize_gpt_oss_splits_words_by_case_run_and_fuses_contractions() {
        // gpt-oss's real pattern folds a trailing contraction suffix into
        // the same segment as the word before it (unlike GPT-2/Qwen2/
        // Llama 3's patterns in this file, which always split "don't" into
        // ["don", "'t"]), and splits a word by case run (upper-run then
        // lower-run) instead of treating all letters uniformly.
        assert_eq!(Bpe::pretokenize_gpt_oss("don't"), vec!["don't"]);
        assert_eq!(Bpe::pretokenize_gpt_oss("DON'T"), vec!["DON'T"]);
        assert_eq!(Bpe::pretokenize_gpt_oss("He said hi."), vec!["He", " said", " hi", "."]);
        assert_eq!(Bpe::pretokenize_gpt_oss("HelloWorld"), vec!["Hello", "World"]);
        assert_eq!(Bpe::pretokenize_gpt_oss("HELLO"), vec!["HELLO"]);
    }

    #[test]
    fn pretokenize_gpt_oss_groups_digits_up_to_three_and_handles_trailing_whitespace() {
        assert_eq!(Bpe::pretokenize_gpt_oss("2024"), vec!["202", "4"]);
        assert_eq!(Bpe::pretokenize_gpt_oss("ab  "), vec!["ab", "  "]);
        assert_eq!(Bpe::pretokenize_gpt_oss("ab "), vec!["ab", " "]);
        assert_eq!(Bpe::pretokenize_gpt_oss("ab   cd"), vec!["ab", "  ", " cd"]);
    }

    /// Requires `models/distilgpt2/{vocab.json,merges.txt}` (see
    /// `scripts/fetch_hf_model.py`): skips with a message instead of
    /// failing when it's not present, same reasoning as
    /// `load_real_llama3_tokenizer` below (CI doesn't download this
    /// ungated model either, see issue #158).
    fn load_real_gpt2_tokenizer() -> Option<Bpe> {
        match Bpe::load("models/distilgpt2/vocab.json", "models/distilgpt2/merges.txt") {
            Ok(b) => Some(b),
            Err(_) => {
                eprintln!("skipping: models/distilgpt2 not present (ungated, see scripts/fetch_hf_model.py)");
                None
            }
        }
    }

    #[test]
    fn encode_matches_known_gpt2_ids() {
        let Some(bpe) = load_real_gpt2_tokenizer() else { return };
        assert_eq!(bpe.encode("Hello world"), vec![15496, 995]);
        let mut pending = Vec::new();
        let decoded: String = [15496u32, 995].iter().map(|&id| bpe.decode_token_streaming(id, &mut pending)).collect();
        assert_eq!(decoded, "Hello world");
    }

    /// Encodes `text`, asserts the ids match `expected`, then decodes those
    /// ids back one at a time through `decode_token_streaming` and asserts
    /// the round trip reproduces `text` exactly -- the same path streaming
    /// generation uses, so this also doubles as a streaming-decode check
    /// for inputs likely to land across multiple BPE tokens.
    fn assert_encode_and_roundtrip(bpe: &Bpe, text: &str, expected: &[u32]) {
        let ids = bpe.encode(text);
        assert_eq!(ids, expected, "unexpected token ids for {text:?}");
        let mut pending = Vec::new();
        let decoded: String = ids.iter().map(|&id| bpe.decode_token_streaming(id, &mut pending)).collect();
        assert!(pending.is_empty(), "leftover undecoded bytes for {text:?}");
        assert_eq!(decoded, text, "round trip mismatch for {text:?}");
    }

    /// Expected ids below are generated by an independent, from-scratch
    /// reimplementation of the standard GPT-2 BPE algorithm (byte<->unicode
    /// map, regex pre-tokenizer, merge-by-rank), run against the very same
    /// `models/distilgpt2/{vocab.json,merges.txt}` -- not derived from this
    /// file's own `encode`/`decode_token_streaming`, so agreement is a real
    /// check and not circular. See issue #24.
    #[test]
    fn encode_handles_unicode_and_whitespace_edge_cases() {
        let Some(bpe) = load_real_gpt2_tokenizer() else { return };

        // Emoji: each is itself multiple Unicode scalars' worth of UTF-8
        // bytes, split across several BPE tokens.
        assert_encode_and_roundtrip(&bpe, "Hello \u{1F44B} world \u{1F389}", &[15496, 50169, 233, 995, 12520, 236, 231]);

        // Same rendered character, two different byte sequences: a
        // precomposed "é" (one Unicode scalar) vs. "e" + a combining acute
        // accent (two scalars) -- they must NOT tokenize the same way.
        assert_encode_and_roundtrip(&bpe, "\u{e9}clair", &[2634, 27659]);
        assert_encode_and_roundtrip(&bpe, "e\u{301}clair", &[68, 136, 223, 27659]);

        // Non-Latin scripts: Cyrillic, CJK, and Arabic (right-to-left --
        // the byte-level BPE pre-tokenizer has no notion of direction, it
        // just walks bytes, so this is a case where that indifference
        // actually helps rather than hurts).
        assert_encode_and_roundtrip(&bpe, "\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}, \u{43c}\u{438}\u{440}!", &[140, 253, 21169, 18849, 38857, 16843, 20375, 11, 12466, 120, 18849, 21169, 0]);
        assert_encode_and_roundtrip(&bpe, "\u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c}", &[19526, 254, 25001, 121, 171, 120, 234, 10310, 244, 45911, 234]);
        assert_encode_and_roundtrip(&bpe, "\u{645}\u{631}\u{62d}\u{628}\u{627} \u{628}\u{627}\u{644}\u{639}\u{627}\u{644}\u{645}", &[25405, 26897, 148, 255, 39848, 12919, 17550, 101, 23525, 44690, 23525, 25405]);

        // Runs of whitespace (spaces, a tab, blank lines) mixed with
        // punctuation.
        assert_encode_and_roundtrip(&bpe, "a,  b.\tc\n\nd", &[64, 11, 220, 275, 13, 197, 66, 198, 198, 67]);
        assert_encode_and_roundtrip(&bpe, "foo   !!!   bar", &[21943, 220, 220, 220, 10185, 220, 220, 2318]);

        // Degenerate inputs: empty, a single byte, and one long run of the
        // same character with no separators to force many merge rounds.
        assert_encode_and_roundtrip(&bpe, "", &[]);
        assert_encode_and_roundtrip(&bpe, "a", &[64]);
        let long_run = "a".repeat(2000);
        let expected_long_run = vec![24794u32; 500]; // 24794 = "aaaa" (4 a's)
        assert_encode_and_roundtrip(&bpe, &long_run, &expected_long_run);
    }

    /// Requires `models/Qwen2.5-0.5B/{vocab.json,merges.txt}`: skips with a
    /// message instead of failing when it's not present, same reasoning as
    /// `load_real_gpt2_tokenizer` above (CI doesn't download this ungated
    /// model either, see issue #158).
    fn load_real_qwen2_tokenizer() -> Option<Bpe> {
        match Bpe::load_qwen2("models/Qwen2.5-0.5B/vocab.json", "models/Qwen2.5-0.5B/merges.txt", "models/Qwen2.5-0.5B/tokenizer.json") {
            Ok(b) => Some(b),
            Err(_) => {
                eprintln!("skipping: models/Qwen2.5-0.5B not present (ungated, see scripts/fetch_hf_model.py)");
                None
            }
        }
    }

    /// Expected ids generated by the independent `tokenizers` Python
    /// library (v0.20.3) against the same real vocab/merges, not derived
    /// from this file's own `encode` -- cases chosen specifically to
    /// exercise where `pretokenize_qwen2` differs from GPT-2's
    /// `pretokenize`: punctuation fused into a following word
    /// ("co-worker", "e-mail"), digits split one at a time ("2024"), and
    /// mixed whitespace/newlines.
    #[test]
    fn encode_matches_known_qwen2_ids_via_independent_library() {
        let Some(bpe) = load_real_qwen2_tokenizer() else { return };
        assert_encode_and_roundtrip(&bpe, "Hello world", &[9707, 1879]);
        assert_encode_and_roundtrip(&bpe, "co-worker", &[1015, 65516]);
        assert_encode_and_roundtrip(&bpe, "e-mail", &[68, 11468]);
        assert_encode_and_roundtrip(&bpe, "The year 2024 was odd", &[785, 1042, 220, 17, 15, 17, 19, 572, 10322]);
        assert_encode_and_roundtrip(&bpe, "a, b.\tc\n\nd", &[64, 11, 293, 13, 1444, 271, 67]);
        assert_encode_and_roundtrip(&bpe, "\u{4f60}\u{597d}\u{4e16}\u{754c}", &[108386, 99489]);
        assert_encode_and_roundtrip(&bpe, "Hello \u{1F44B} world \u{1F389}", &[9707, 61804, 233, 1879, 11162, 236, 231]);
        assert_encode_and_roundtrip(&bpe, "don't can't it's", &[15007, 944, 646, 944, 432, 594]);
        assert_encode_and_roundtrip(&bpe, "DON'T", &[84641, 17323]);
        assert_encode_and_roundtrip(&bpe, "  multiple   spaces  ", &[220, 5248, 256, 12621, 256]);
        assert_encode_and_roundtrip(&bpe, "line1\nline2", &[1056, 16, 198, 1056, 17]);
        assert_encode_and_roundtrip(&bpe, "", &[]);
    }

    /// Expected ids generated the same way as the test above (independent
    /// `tokenizers` library, same real checkpoint), but for text containing
    /// literal ChatML special-token strings (`<|im_start|>`/`<|im_end|>`) --
    /// exactly what #54's chat template rendering produces. These tokens
    /// live only in `tokenizer.json`'s `added_tokens`, not `vocab.json`
    /// (see `load_qwen2`'s doc comment): without the `added`-token
    /// splitting `encode_pieces` does, each would be BPE'd byte-by-byte as
    /// ordinary punctuation instead of becoming the single real token id.
    #[test]
    fn encode_splits_literal_chatml_special_tokens() {
        let Some(bpe) = load_real_qwen2_tokenizer() else { return };
        assert_encode_and_roundtrip(
            &bpe,
            "<|im_start|>user\nExtract the name.<|im_end|>\n<|im_start|>assistant\n",
            &[151644, 872, 198, 28959, 279, 829, 13, 151645, 198, 151644, 77091, 198],
        );
    }

    /// Requires `models/Llama-3.2-1B/tokenizer.json` (gated on Hugging
    /// Face, not committed -- see the README's model-download section):
    /// skips with a clear message instead of failing when it's not
    /// present, same reasoning as `sp_bpe.rs`'s equivalent.
    fn load_real_llama3_tokenizer() -> Option<Bpe> {
        match Bpe::load_llama3("models/Llama-3.2-1B/tokenizer.json") {
            Ok(t) => Some(t),
            Err(_) => {
                eprintln!("skipping: models/Llama-3.2-1B/tokenizer.json not present (gated model, needs a Hugging Face token)");
                None
            }
        }
    }

    fn assert_llama3_encode_and_roundtrip(bpe: &Bpe, text: &str, expected_ids_after_bos: &[u32]) {
        let ids = bpe.encode(text);
        assert_eq!(ids[0], bpe.bos_id.unwrap(), "encode must prepend <|begin_of_text|>");
        assert_eq!(&ids[1..], expected_ids_after_bos, "unexpected token ids for {text:?}");
        let mut pending = Vec::new();
        let decoded: String = ids[1..].iter().map(|&id| bpe.decode_token_streaming(id, &mut pending)).collect();
        assert!(pending.is_empty(), "leftover undecoded bytes for {text:?}");
        assert_eq!(decoded, text, "round trip mismatch for {text:?}");
    }

    /// Expected ids generated by the independent `tokenizers` Python
    /// library (v0.20.3) against the real `models/Llama-3.2-1B/
    /// tokenizer.json`, not derived from this file's own `encode`. Same
    /// cases as the Qwen2 test above, for a direct side-by-side of where
    /// the two families tokenize identical input differently (e.g.
    /// "2024": Qwen2 splits every digit, Llama 3 groups up to 3 -- " 2024"
    /// -> " ", "202", "4"), plus the always-prepended `<|begin_of_text|>`
    /// and an empty string still getting it.
    #[test]
    fn encode_matches_known_llama3_ids_via_independent_library() {
        let Some(bpe) = load_real_llama3_tokenizer() else { return };
        assert_llama3_encode_and_roundtrip(&bpe, "Hello world", &[9906, 1917]);
        assert_llama3_encode_and_roundtrip(&bpe, "co-worker", &[1030, 66616]);
        assert_llama3_encode_and_roundtrip(&bpe, "e-mail", &[68, 11724]);
        assert_llama3_encode_and_roundtrip(&bpe, "The year 2024 was odd", &[791, 1060, 220, 2366, 19, 574, 10535]);
        assert_llama3_encode_and_roundtrip(&bpe, "a, b.\tc\n\nd", &[64, 11, 293, 13, 1470, 271, 67]);
        assert_llama3_encode_and_roundtrip(&bpe, "\u{4f60}\u{597d}\u{4e16}\u{754c}", &[57668, 53901, 102616]);
        assert_llama3_encode_and_roundtrip(&bpe, "Hello \u{1F44B} world \u{1F389}", &[9906, 62904, 233, 1917, 11410, 236, 231]);
        assert_llama3_encode_and_roundtrip(&bpe, "don't can't it's", &[15357, 956, 649, 956, 433, 596]);
        assert_llama3_encode_and_roundtrip(&bpe, "DON'T", &[85741, 17773]);
        assert_llama3_encode_and_roundtrip(&bpe, "  multiple   spaces  ", &[220, 5361, 256, 12908, 256]);
        assert_llama3_encode_and_roundtrip(&bpe, "line1\nline2", &[1074, 16, 198, 1074, 17]);
        assert_llama3_encode_and_roundtrip(&bpe, "", &[]);
    }

    /// Requires `models/gpt-oss-20b/tokenizer.json` (gated on Hugging
    /// Face, not committed): skips with a clear message instead of
    /// failing when it's not present, same reasoning as
    /// `load_real_llama3_tokenizer` above.
    fn load_real_gpt_oss_tokenizer() -> Option<Bpe> {
        match Bpe::load_gpt_oss("models/gpt-oss-20b/tokenizer.json") {
            Ok(t) => Some(t),
            Err(_) => {
                eprintln!("skipping: models/gpt-oss-20b/tokenizer.json not present (gated model, needs a Hugging Face token)");
                None
            }
        }
    }

    /// No independent reference ids yet (unlike the Llama 3/Qwen2 tests
    /// above) -- just checks the real vocab/merges load, that no token is
    /// auto-prepended (gpt-oss's `ByteLevel` post-processor, unlike Llama
    /// 3's `TemplateProcessing`), and that encode/decode round-trips a few
    /// cases that exercise the case-run and contraction-fusing pretokenizer.
    #[test]
    fn encode_roundtrips_with_real_gpt_oss_tokenizer_and_prepends_no_bos() {
        let Some(bpe) = load_real_gpt_oss_tokenizer() else { return };
        assert_eq!(bpe.bos_id, None, "gpt-oss's ByteLevel post-processor must not auto-prepend a token");
        for text in ["Hello world", "don't can't it's", "DON'T", "HelloWorld", "The year 2024 was odd", "\u{4f60}\u{597d}\u{4e16}\u{754c}"] {
            let ids = bpe.encode(text);
            let mut pending = Vec::new();
            let decoded: String = ids.iter().map(|&id| bpe.decode_token_streaming(id, &mut pending)).collect();
            assert!(pending.is_empty(), "leftover undecoded bytes for {text:?}");
            assert_eq!(decoded, text, "round trip mismatch for {text:?}");
        }
    }

    /// Builds a minimal `Bpe` by hand (no vocab.json/merges.txt needed):
    /// `decode_token_streaming` only ever touches `decoder` and
    /// `byte_decoder`.
    fn tiny_bpe(decoder: HashMap<u32, String>) -> Bpe {
        let byte_encoder = byte_to_unicode();
        let byte_decoder: HashMap<char, u8> = byte_encoder.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Bpe { encoder: HashMap::new(), decoder, merges: HashMap::new(), byte_encoder, byte_decoder, pretokenize_fn: Bpe::pretokenize, bos_id: None, added: Vec::new() }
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
        let Some(bpe) = load_real_gpt2_tokenizer() else { return };
        let ids = [15496u32, 995];
        let mut pending = Vec::new();
        let streamed: String = ids.iter().map(|&id| bpe.decode_token_streaming(id, &mut pending)).collect();
        assert!(pending.is_empty());
        assert_eq!(streamed, "Hello world");
    }
}
