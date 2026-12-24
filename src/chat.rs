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
//!
//! #56 adds tool/function-calling support on top of this: passing `tools`
//! (a JSON array of tool definitions, converted to Jinja values by
//! `json_to_minijinja` below) activates the real template's own
//! tool-calling branches -- already present and dormant in Qwen2/Qwen3's
//! and Llama 3's real templates, confirmed from their actual
//! `chat_template` source, so there's no family-specific prompt logic to
//! write here, same reasoning as the rest of this file. Only *detecting*
//! and *parsing* a tool call out of the model's response (`detect_tool_call`)
//! is family-specific, because the real templates disagree on how a tool
//! call is written back: Qwen wraps it in `<tool_call>...</tool_call>`
//! tags, Llama 3 writes a bare JSON object as the entire turn with no
//! delimiter at all. Actually *executing* a tool, and feeding its result
//! back as a new turn to continue the conversation, is explicitly out of
//! scope (see issue #56): that's a multi-turn loop that belongs with the
//! future API server (#6), which is where conversation state across
//! requests would actually live.

use crate::json;
use minijinja::{context, Environment, Error, ErrorKind, Value};
use std::collections::BTreeMap;
use std::fs;

/// Converts a parsed `json::Value` (quern's own hand-rolled JSON, used for
/// `--tools`' input file) into a `minijinja::Value` the template engine can
/// render -- e.g. with `tools | tojson`, or iterated over directly, exactly
/// as the real templates do. A JSON number with no fractional part becomes
/// an integer `Value`, not a float, so `{{ x | tojson }}` on a tool
/// definition's schema prints `1`, not `1.0` -- JSON Schema's `"type":
/// "integer"` fields and the like are written by hand as whole numbers in
/// a tools file, and nothing here should be rewriting them.
fn json_to_minijinja(v: &json::Value) -> Value {
    match v {
        json::Value::Null => Value::from(()),
        json::Value::Bool(b) => Value::from(*b),
        json::Value::Num(n) => {
            if n.fract() == 0.0 && n.abs() < 9e15 {
                Value::from(*n as i64)
            } else {
                Value::from(*n)
            }
        }
        json::Value::Str(s) => Value::from(s.as_str()),
        json::Value::Arr(items) => Value::from(items.iter().map(json_to_minijinja).collect::<Vec<_>>()),
        json::Value::Obj(map) => Value::from(map.iter().map(|(k, v)| (k.clone(), json_to_minijinja(v))).collect::<BTreeMap<_, _>>()),
    }
}

/// A tool call the model asked for, parsed out of its generated text by
/// `detect_tool_call`. `arguments` is left as a parsed `json::Value`
/// (rather than re-flattened into a specific shape) since different
/// families name the same concept differently in their raw output
/// (`"arguments"` for Qwen2/Qwen3, `"parameters"` for Llama 3 -- both
/// resolved to this one field by `detect_tool_call`) and a caller executing
/// the tool needs the real structure, not a reformatted guess at it.
pub struct ToolCall {
    pub name: String,
    pub arguments: json::Value,
}

/// Looks for a tool call in a model's generated text and parses it out, or
/// `None` if the text doesn't look like one -- only meaningful to call when
/// `--tools` was actually passed to this generation (see `generate.rs`'s
/// `run`): without that, an ordinary JSON-shaped answer (e.g. this
/// project's own JSON-extraction manual-verification prompts, see
/// `docs/models/qwen3.md`) would otherwise be misread as a tool call,
/// since Llama 3's format for one is indistinguishable from any other bare
/// JSON object on the surface.
///
/// Two real formats, both confirmed from the actual downloaded templates,
/// handled here:
/// - ChatML (Qwen2/Qwen3): `<tool_call>\n{"name": ..., "arguments": ...}\n
///   </tool_call>` -- the content between the first matching pair of tags.
/// - Llama 3: the entire turn is a bare `{"name": ..., "parameters": ...}`
///   object -- confirmed from a real generation to actually be prefixed
///   with the literal `<|python_tag|>` token (stripped before parsing; not
///   documented in the repo's own `chat_template` source, a learned model
///   behavior rather than something the template inserts), with no other
///   delimiter -- detected by the remaining trimmed text parsing as a JSON
///   object with a string `"name"` field.
pub fn detect_tool_call(text: &str) -> Option<ToolCall> {
    // Llama 3's "builtin tool calling" format: a tool-call turn is
    // prefixed with the literal `<|python_tag|>` token before the bare
    // JSON object -- confirmed directly from a real
    // `Llama-3.2-1B-Instruct --chat --tools` generation, not documented
    // anywhere in that repo's own `chat_template` source (the prefix is
    // the model's learned behavior, not something the template inserts).
    let text = text.trim().strip_prefix("<|python_tag|>").unwrap_or(text.trim());
    let candidate = if let Some(start) = text.find("<tool_call>") {
        let after = &text[start + "<tool_call>".len()..];
        let end = after.find("</tool_call>")?;
        after[..end].trim()
    } else {
        text.trim()
    };
    if !(candidate.starts_with('{') && candidate.ends_with('}')) {
        return None;
    }
    let parsed = json::parse(candidate).ok()?;
    let name = parsed.get("name").and_then(json::Value::as_str)?.to_string();
    let arguments = parsed.get("arguments").or_else(|| parsed.get("parameters")).cloned().unwrap_or_else(|| json::Value::Obj(Default::default()));
    Some(ToolCall { name, arguments })
}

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
    ///
    /// `tools`, when `Some`, must be a `json::Value::Arr` of tool
    /// definitions (name/description/parameters, the JSON-Schema-ish shape
    /// both Qwen2/Qwen3's and Llama 3's real templates expect) -- converted
    /// to Jinja values by `json_to_minijinja` and exposed as the `tools`
    /// context variable, which real templates already branch on (`{%- if
    /// tools %}`); `None` leaves it genuinely undefined, same reasoning as
    /// `enable_thinking` above, so a repo whose template never checks
    /// `tools` at all is unaffected either way.
    pub fn render(&self, system: Option<&str>, user: &str, disable_thinking: bool, tools: Option<&json::Value>) -> Result<String, String> {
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
        let tools_value = tools.map(json_to_minijinja).unwrap_or(Value::UNDEFINED);
        tmpl.render(context! {
            messages,
            add_generation_prompt => true,
            bos_token => self.bos_token.clone(),
            eos_token => self.eos_token.clone(),
            enable_thinking,
            tools => tools_value,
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
        let out = tmpl.render(Some("be terse"), "hello", false, None).unwrap();
        assert_eq!(out, "<|im_start|>system\nbe terse<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn renders_without_a_system_turn() {
        let tmpl = ChatTemplate {
            source: "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}".to_string(),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        assert_eq!(tmpl.render(None, "hi", false, None).unwrap(), "[user:hi]");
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
        assert_eq!(tmpl.render(None, "  role:payload  ", false, None).unwrap(), "payload");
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
        assert_eq!(tmpl.render(None, "hi", true, None).unwrap(), "assistant<think></think>");
        assert_eq!(tmpl.render(None, "hi", false, None).unwrap(), "assistant");
    }

    #[test]
    fn eos_token_reads_back_what_was_loaded() {
        let tmpl = ChatTemplate { source: String::new(), bos_token: String::new(), eos_token: "<|eot_id|>".to_string() };
        assert_eq!(tmpl.eos_token(), "<|eot_id|>");
    }

    /// Mirrors the construct both Qwen2/Qwen3's and Llama 3's real
    /// templates use (`{%- if tools %}` ... `{%- for tool in tools %}`):
    /// `Some` must make the branch fire and the loop see every tool's
    /// fields (including a nested `parameters` object, and an integer that
    /// must round-trip as `1`, not `1.0` -- see `json_to_minijinja`'s doc
    /// comment); `None` must leave it undefined, same as `enable_thinking`.
    #[test]
    fn tools_activates_the_templates_own_tool_branch_with_real_fields() {
        let tmpl = ChatTemplate {
            source: "{% if tools %}{% for t in tools %}{{ t.name }}:{{ t.parameters.type }}:{{ t.parameters.count }};{% endfor %}{% else %}NONE{% endif %}".to_string(),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        let tools = json::parse(r#"[{"name": "get_weather", "parameters": {"type": "object", "count": 1}}]"#).unwrap();
        assert_eq!(tmpl.render(None, "hi", false, Some(&tools)).unwrap(), "get_weather:object:1;");
        assert_eq!(tmpl.render(None, "hi", false, None).unwrap(), "NONE");
    }

    #[test]
    fn detect_tool_call_parses_chatml_style_with_tool_call_tags() {
        let text = "some preamble\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\ntrailer";
        let call = detect_tool_call(text).expect("should detect a tool call");
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments.get("city").unwrap().as_str(), Some("Paris"));
    }

    #[test]
    fn detect_tool_call_parses_llama_style_bare_json_with_parameters_key() {
        let text = "  {\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}  ";
        let call = detect_tool_call(text).expect("should detect a tool call");
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments.get("city").unwrap().as_str(), Some("Paris"));
    }

    /// The exact shape a real `Llama-3.2-1B-Instruct --chat --tools`
    /// generation produced: `<|python_tag|>` immediately before the bare
    /// JSON object, no other delimiter. Without stripping the prefix, the
    /// `starts_with('{')` check below would reject this text outright.
    #[test]
    fn detect_tool_call_strips_llamas_python_tag_prefix() {
        let text = "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}";
        let call = detect_tool_call(text).expect("should detect a tool call");
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments.get("city").unwrap().as_str(), Some("Paris"));
    }

    #[test]
    fn detect_tool_call_returns_none_for_plain_prose() {
        assert!(detect_tool_call("The weather in Paris is sunny.").is_none());
    }

    #[test]
    fn detect_tool_call_returns_none_for_json_without_a_name_field() {
        // Distinguishes a genuine tool call from an ordinary JSON-shaped
        // answer (e.g. this project's own JSON-extraction manual-
        // verification prompts, see docs/models/qwen3.md) that happens to
        // also be a bare JSON object but was never meant as a tool call.
        assert!(detect_tool_call(r#"{"email": "jane@example.com", "amount": 420.50}"#).is_none());
    }
}
