//! Chat template rendering (issue #54): an instruct/chat-tuned repo ships
//! its real prompt format as a Jinja2 template string in
//! `tokenizer_config.json`'s `chat_template` field. Executed here with a
//! real Jinja engine (`minijinja`, plus `minijinja-contrib`'s `pycompat`
//! for the Python string methods -- `.split`, `.strip`, `.startswith`, ...
//! -- these templates lean on) instead of reimplemented by hand per
//! family: verified end-to-end against `Qwen3-0.6B`'s ChatML template and
//! `Llama-3.2-1B-Instruct`'s header-token one, which differ a lot
//! structurally (tool-calling branches, Qwen3's `<think>`/reasoning-content
//! splitting, `namespace()`, Python-style slicing like `messages[::-1]`)
//! -- running the real template handles all of that for free, including
//! families not special-cased anywhere in this file.
//!
//! A repo with no `chat_template` field at all -- e.g. the *base*,
//! non-instruct `meta-llama/Llama-3.2-1B` this project also tests against,
//! confirmed to lack the field entirely in its real `tokenizer_config.json`
//! -- has none to load: `load` returns `None`, same as a missing file,
//! both legitimate, neither an error to guess a template for.

use crate::json;
use minijinja::{context, Environment, Error, ErrorKind, Value};
use std::fs;

pub struct ChatTemplate {
    source: String,
    bos_token: String,
    eos_token: String,
}

impl ChatTemplate {
    /// `None` if `tokenizer_config.json` is absent, or present but missing
    /// (or JSON `null` for) its `chat_template` field.
    pub fn load(dir: &str) -> Option<ChatTemplate> {
        let path = format!("{}/tokenizer_config.json", dir.trim_end_matches('/'));
        let src = fs::read_to_string(&path).ok()?;
        let root = json::parse(&src).ok()?;
        let source = root.get("chat_template").and_then(json::Value::as_str)?.to_string();
        Some(ChatTemplate { source, bos_token: Self::token_string(&root, "bos_token"), eos_token: Self::token_string(&root, "eos_token") })
    }

    /// `bos_token`/`eos_token` in `tokenizer_config.json` are usually a
    /// plain string, sometimes JSON `null` (no such token for this family
    /// -- confirmed for Qwen3's `bos_token`, which ChatML never uses), and
    /// occasionally a nested `AddedToken` object (`{"content": "...", ...}`)
    /// instead of a bare string. Handles all three, defaulting to "" so a
    /// template that unconditionally prints an unset one (none tested here
    /// do) never leaks a literal "null" into the rendered prompt.
    fn token_string(root: &json::Value, field: &str) -> String {
        let Some(v) = root.get(field) else { return String::new() };
        v.as_str().map(str::to_string).or_else(|| v.get("content").and_then(json::Value::as_str).map(str::to_string)).unwrap_or_default()
    }

    /// The literal turn-end token text (e.g. `<|im_end|>`, `<|eot_id|>`),
    /// empty if the repo doesn't set one. The generation loop resolves this
    /// to a token id via `Bpe::token_to_id` and stops on it -- not
    /// necessarily the same id as `config.json`'s own `eos_token_id` (see
    /// `generate.rs`'s `run`, which checks both).
    pub fn eos_token(&self) -> &str {
        &self.eos_token
    }

    /// Renders one user turn (plus an optional system turn ahead of it)
    /// with `add_generation_prompt` set -- the same text
    /// `tokenizer.apply_chat_template(messages, add_generation_prompt=True)`
    /// would produce on the Python side, ready to tokenize as-is (see
    /// `Bpe::encode_no_bos`: the template itself is responsible for any
    /// leading bos token a family needs, e.g. Llama 3's `{{- bos_token }}`).
    ///
    /// `disable_thinking` maps to the real `enable_thinking=False` kwarg
    /// `apply_chat_template` takes for reasoning models: Qwen3's template
    /// checks `enable_thinking is defined and enable_thinking is false`
    /// (confirmed from its real `chat_template`) and, only then, seeds the
    /// prompt with an already-closed empty `<think>\n\n</think>\n\n` block
    /// so the model skips straight to a final answer -- when `false`, the
    /// variable is left genuinely undefined (`Value::UNDEFINED`, not a
    /// `null`/`false` that happens to also render falsy) so a template that
    /// never heard of `enable_thinking` (Llama 3's) behaves exactly as if
    /// the argument were never passed, matching the real Python kwarg's
    /// all-or-nothing semantics.
    pub fn render(&self, system: Option<&str>, user: &str, disable_thinking: bool) -> Result<String, String> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // HF chat templates commonly call this helper (e.g. Llama 3's, when
        // required template inputs are missing) to fail with a specific
        // message instead of silently producing a malformed prompt -- real
        // Jinja2 exposes it as a global in `apply_chat_template`, minijinja
        // doesn't by default, so it's added here to match.
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
        env.add_template("chat", &self.source).map_err(|e| format!("template chat non valido: {e}"))?;
        let tmpl = env.get_template("chat").map_err(|e| e.to_string())?;

        let mut messages = Vec::new();
        if let Some(s) = system {
            messages.push(context! { role => "system", content => s });
        }
        messages.push(context! { role => "user", content => user });

        let enable_thinking = if disable_thinking { Value::from(false) } else { Value::UNDEFINED };
        tmpl.render(context! {
            messages,
            add_generation_prompt => true,
            bos_token => self.bos_token.clone(),
            eos_token => self.eos_token.clone(),
            enable_thinking,
        })
        .map_err(|e| format!("rendering template chat fallito: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_returns_none_without_tokenizer_config() {
        assert!(ChatTemplate::load("models/this-dir-does-not-exist").is_none());
    }

    /// `models/Llama-3.2-1B` is the real, gated *base* repo this project
    /// already downloads for the Llama family's other tests -- confirmed
    /// directly from its real `tokenizer_config.json` to have no
    /// `chat_template` field at all (unlike `-Instruct` repos), so `load`
    /// must return `None` here too, not a template that was never shipped.
    #[test]
    fn load_returns_none_for_a_base_non_instruct_repo() {
        if !std::path::Path::new("models/Llama-3.2-1B/tokenizer_config.json").exists() {
            eprintln!("skipping: models/Llama-3.2-1B/tokenizer_config.json not present (gated model)");
            return;
        }
        assert!(ChatTemplate::load("models/Llama-3.2-1B").is_none());
    }

    /// A minimal ChatML template, exercising the same constructs (role
    /// comparison, `add_generation_prompt`, a loop over `messages`) real
    /// Qwen2/Qwen3 templates use, without depending on a downloaded repo.
    #[test]
    fn renders_system_and_user_turns_with_generation_prompt() {
        let tmpl = ChatTemplate {
            source: "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}".to_string(),
            bos_token: String::new(),
            eos_token: "<|im_end|>".to_string(),
        };
        let out = tmpl.render(Some("be terse"), "hello", false).unwrap();
        assert_eq!(out, "<|im_start|>system\nbe terse<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn renders_without_a_system_turn() {
        let tmpl = ChatTemplate {
            source: "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}".to_string(),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        assert_eq!(tmpl.render(None, "hi", false).unwrap(), "[user:hi]");
    }

    /// Exercises the Python-string-method (`pycompat`) and `raise_exception`
    /// support real templates (Qwen3's reasoning-content split, Llama 3's
    /// missing-input checks) actually rely on -- not just plain substitution.
    #[test]
    fn supports_python_string_methods_and_raise_exception() {
        let tmpl = ChatTemplate {
            source: "{% if messages|length == 0 %}{{ raise_exception('no messages') }}{% endif %}{{ messages[0].content.strip().split(':')[1] }}".to_string(),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        assert_eq!(tmpl.render(None, "  role:payload  ", false).unwrap(), "payload");
    }

    /// The exact construct Qwen3's real template uses (see its doc comment
    /// above `render`): `disable_thinking: true` must seed the closed
    /// `<think></think>` block, `false` must leave the variable genuinely
    /// undefined rather than defined-but-falsy, so a template that never
    /// checks `enable_thinking` at all is unaffected either way.
    #[test]
    fn disable_thinking_only_triggers_the_seeded_empty_think_block_when_true() {
        let tmpl = ChatTemplate {
            source: "assistant{% if enable_thinking is defined and enable_thinking is false %}<think></think>{% endif %}".to_string(),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        assert_eq!(tmpl.render(None, "hi", true).unwrap(), "assistant<think></think>");
        assert_eq!(tmpl.render(None, "hi", false).unwrap(), "assistant");
    }

    #[test]
    fn eos_token_reads_back_what_was_loaded() {
        let tmpl = ChatTemplate { source: String::new(), bos_token: String::new(), eos_token: "<|eot_id|>".to_string() };
        assert_eq!(tmpl.eos_token(), "<|eot_id|>");
    }
}
