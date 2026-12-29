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
//! both legitimate, neither an error to guess a template for. Issue #134
//! adds one more legitimate shape: a repo (gpt-oss's, confirmed real)
//! whose `tokenizer_config.json` has no `chat_template` field *but* ships
//! the template as its own sibling `chat_template.jinja` file instead --
//! `load` falls back to reading that file before giving up, a small,
//! generic fix (not gpt-oss-specific) for a shipping convention more
//! repos on the Hub are moving to.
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
//! delimiter at all. Actually *executing* a tool is still out of scope --
//! `quern` never calls one itself -- but *representing* a full multi-turn
//! conversation (a prior assistant turn, possibly with its own tool call,
//! and a tool-result turn answering it) is issue #60: `render` takes an
//! ordered `&[ChatMessage]` instead of a fixed system+user pair, so a
//! caller (the HTTP server, #6) can replay a whole conversation, not just
//! its first turn.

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
#[cfg_attr(test, derive(Debug, PartialEq))]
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

/// One turn of a conversation, in the shape `render` needs to feed the
/// real templates (issue #60) -- a deliberately small set, matching what
/// Qwen2/Qwen3's and Llama 3's actual templates branch on (confirmed by
/// reading their real `chat_template` source, not guessed from OpenAI's
/// own docs): `role` plus either plain `content`, or -- for `Assistant`
/// -- optionally one or more tool calls instead of (or alongside) text.
/// There is no `tool_call_id` field anywhere: none of the templates this
/// project has actually tested correlate a `Tool` turn back to a specific
/// call by id -- they rely purely on message order (Llama 3 only ever
/// supports one call at a time anyway; Qwen2/Qwen3 just group however many
/// consecutive `Tool` turns follow one `Assistant` turn). A caller
/// bridging from OpenAI's wire format (which does require `tool_call_id`
/// on a tool message) can and should still validate it against the
/// matching call -- that's a request-shape concern for the caller, not
/// something the template rendering itself needs.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub enum ChatMessage {
    /// At most one, and only as the very first message -- both families'
    /// real templates read `messages[0]['role'] == 'system'` directly, not
    /// a search for a system role anywhere in the list.
    System(String),
    User(String),
    /// `content` is `None` when the turn is a tool call with no text
    /// alongside it (the common case); `tool_calls` is empty for an
    /// ordinary text answer. At least one of the two must be set --
    /// `render`'s caller is expected to have validated that already (see
    /// `server.rs`'s `parse_messages`), not re-checked here.
    Assistant { content: Option<String>, tool_calls: Vec<ToolCall> },
    /// A tool's result, fed back as a new turn. No `name`/`tool_call_id`
    /// (see the enum's own doc comment above).
    Tool(String),
}

/// Builds the Jinja `Value` for one `ChatMessage`, as a real HF chat
/// template actually expects to read it -- confirmed against Llama 3's,
/// Qwen2.5's and Qwen3's real `chat_template` source, not assumed from
/// OpenAI's docs. Built as an explicit `BTreeMap` (not the `context!`
/// macro used elsewhere in this file) specifically so an `Assistant` turn
/// with no tool calls omits the `tool_calls` key *entirely* rather than
/// setting it to an empty list: Llama 3's template tests `'tool_calls' in
/// message`, a Python-style dict-key-membership check -- if the key
/// existed with an empty list, that check would still be true, routing an
/// ordinary text-only assistant turn into the tool-call branch and
/// raising "This model only supports single tool-calls at once!" instead
/// of rendering it as plain text. Qwen2.5/Qwen3's own `{% if
/// message.tool_calls %}` is a truthiness test instead, so it would have
/// worked either way there -- but matching Llama 3's stricter semantics
/// here means one code path is correct for every family tested, not one
/// that happens to work for two of three.
fn message_to_minijinja(m: &ChatMessage) -> Value {
    let mut map: BTreeMap<String, Value> = BTreeMap::new();
    match m {
        ChatMessage::System(s) => {
            map.insert("role".to_string(), Value::from("system"));
            map.insert("content".to_string(), Value::from(s.as_str()));
        }
        ChatMessage::User(s) => {
            map.insert("role".to_string(), Value::from("user"));
            map.insert("content".to_string(), Value::from(s.as_str()));
        }
        ChatMessage::Assistant { content, tool_calls } => {
            map.insert("role".to_string(), Value::from("assistant"));
            map.insert("content".to_string(), Value::from(content.as_deref()));
            if !tool_calls.is_empty() {
                let values: Vec<Value> = tool_calls
                    .iter()
                    .map(|tc| {
                        let mut function = BTreeMap::new();
                        function.insert("name".to_string(), Value::from(tc.name.as_str()));
                        function.insert("arguments".to_string(), json_to_minijinja(&tc.arguments));
                        let mut call = BTreeMap::new();
                        call.insert("function".to_string(), Value::from(function));
                        Value::from(call)
                    })
                    .collect();
                map.insert("tool_calls".to_string(), Value::from(values));
            }
        }
        ChatMessage::Tool(s) => {
            map.insert("role".to_string(), Value::from("tool"));
            map.insert("content".to_string(), Value::from(s.as_str()));
        }
    }
    Value::from(map)
}

pub struct ChatTemplate {
    source: String,
    bos_token: String,
    eos_token: String,
}

impl ChatTemplate {
    /// `None` if `tokenizer_config.json` is absent, or present but missing
    /// (or JSON `null` for) its `chat_template` field *and* there's no
    /// sibling `chat_template.jinja` file either (see below).
    ///
    /// A growing number of real repos on the Hub -- gpt-oss's among them,
    /// confirmed from its real `tokenizer_config.json` (no
    /// `chat_template` field at all) and its real, separate 16.7kB
    /// `chat_template.jinja` file -- ship the template this way instead of
    /// inlining it into `tokenizer_config.json`'s own field. This fallback
    /// is generic, not gpt-oss-specific: any family missing the inline
    /// field gets the same sibling-file check. `bos_token`/`eos_token`
    /// still always come from `tokenizer_config.json` itself, which must
    /// exist either way.
    pub fn load(dir: &str) -> Option<ChatTemplate> {
        let dir = dir.trim_end_matches('/');
        let path = format!("{dir}/tokenizer_config.json");
        let src = fs::read_to_string(&path).ok()?;
        let root = json::parse(&src).ok()?;
        let source = match root.get("chat_template").and_then(json::Value::as_str) {
            Some(s) => s.to_string(),
            None => fs::read_to_string(format!("{dir}/chat_template.jinja")).ok()?,
        };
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

    /// Renders a full conversation (issue #60: any ordered mix of
    /// `ChatMessage` turns, not just one system+user pair) with
    /// `add_generation_prompt` set -- the same text
    /// `tokenizer.apply_chat_template(messages, add_generation_prompt=True)`
    /// would produce on the Python side, ready to tokenize as-is (see
    /// `Bpe::encode_no_bos`: the template itself is responsible for any
    /// leading bos token a family needs, e.g. Llama 3's `{{- bos_token }}`).
    /// `messages` is expected to already be validated by the caller (a
    /// `System` turn only first and at most once, an `Assistant` turn with
    /// `content` or `tool_calls` or both -- see `server.rs`'s
    /// `parse_messages`): a malformed list is passed straight to the real
    /// template, which may render something nonsensical or raise its own
    /// `raise_exception` rather than being caught here.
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
    pub fn render(&self, messages: &[ChatMessage], disable_thinking: bool, tools: Option<&json::Value>) -> Result<String, String> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // HF chat templates commonly call this helper (e.g. Llama 3's, when
        // required template inputs are missing) to fail with a specific
        // message instead of silently producing a malformed prompt -- real
        // Jinja2 exposes it as a global in `apply_chat_template`, minijinja
        // doesn't by default, so it's added here to match.
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
        // Real HF chat templates (gpt-oss's own `chat_template.jinja`:
        // `"Current date: " + strftime_now("%Y-%m-%d")`) can call this --
        // `transformers`' own `apply_chat_template` injects it as
        // `lambda fmt: datetime.now().strftime(fmt)`, minijinja doesn't
        // expose anything like it by default. Generic (not
        // gpt-oss-specific): any template calling it would hit the same
        // "value of type undefined is not callable" render error otherwise.
        env.add_function("strftime_now", |fmt: String| -> Value { Value::from(strftime_now(&fmt)) });
        env.add_template("chat", &self.source).map_err(|e| format!("template chat non valido: {e}"))?;
        let tmpl = env.get_template("chat").map_err(|e| e.to_string())?;

        let messages: Vec<Value> = messages.iter().map(message_to_minijinja).collect();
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

/// `strftime_now(fmt)`'s own implementation: formats the current UTC
/// wall-clock time, supporting the handful of directives real templates
/// actually use (`%Y %m %d %H %M %S`) -- no `chrono`/`time` dependency,
/// since a one-off date stamp doesn't warrant one (date math via the
/// well-known civil-from-days algorithm, not a new crate).
fn strftime_now(fmt: &str) -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs_total = now.as_secs();
    let days = (secs_total / 86400) as i64;
    let secs_of_day = secs_total % 86400;
    let (year, month, day) = civil_from_days(days);
    fmt.replace("%Y", &format!("{year:04}"))
        .replace("%m", &format!("{month:02}"))
        .replace("%d", &format!("{day:02}"))
        .replace("%H", &format!("{:02}", secs_of_day / 3600))
        .replace("%M", &format!("{:02}", (secs_of_day % 3600) / 60))
        .replace("%S", &format!("{:02}", secs_of_day % 60))
}

/// Howard Hinnant's `civil_from_days`: days since the Unix epoch
/// (1970-01-01) to a proleptic-Gregorian `(year, month, day)`, valid for
/// every day representable by `SystemTime`. Reference:
/// <https://howardhinnant.github.io/date_algorithms.html#civil_from_days>.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds the same single-turn conversation the pre-#60 tests used
    /// (optional system + one user turn), so those tests stay unchanged
    /// in substance, only in how they build the `messages` argument.
    fn single_turn(system: Option<&str>, user: &str) -> Vec<ChatMessage> {
        let mut messages = Vec::new();
        if let Some(s) = system {
            messages.push(ChatMessage::System(s.to_string()));
        }
        messages.push(ChatMessage::User(user.to_string()));
        messages
    }

    #[test]
    fn load_returns_none_without_tokenizer_config() {
        assert!(ChatTemplate::load("models/this-dir-does-not-exist").is_none());
    }

    /// `load`'s sibling-`chat_template.jinja` fallback (see its own doc
    /// comment) -- a `tokenizer_config.json` with no `chat_template`
    /// field, same real shape as gpt-oss's, plus a separate
    /// `chat_template.jinja` file next to it, must still produce a
    /// working template instead of `None`.
    #[test]
    fn load_falls_back_to_a_sibling_chat_template_jinja_file() {
        let dir = std::env::temp_dir().join(format!("quern-test-chat-template-jinja-fallback-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("tokenizer_config.json"), r#"{"bos_token": "<|startoftext|>", "eos_token": "<|return|>"}"#).unwrap();
        fs::write(dir.join("chat_template.jinja"), "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}").unwrap();

        let tmpl = ChatTemplate::load(dir.to_str().unwrap()).expect("chat_template.jinja fallback must be picked up");
        assert_eq!(tmpl.eos_token(), "<|return|>");
        assert_eq!(tmpl.render(&single_turn(None, "hi"), false, None).unwrap(), "[user:hi]");

        fs::remove_dir_all(&dir).ok();
    }

    /// `models/gpt-oss-20b-BF16`'s real `chat_template.jinja`
    /// (`unsloth/gpt-oss-20b-BF16`, Harmony format) calls `strftime_now`
    /// -- a real `transformers`-provided global this project's own
    /// RunPod qualification run (issue #134) found missing: every
    /// `/v1/chat/completions` request failed render with "value of type
    /// undefined is not callable", surfaced as an opaque HTTP 400
    /// because `scripts/qualify.py`'s own error-reporting has a separate,
    /// pre-existing gap (it only treats a non-JSON error body as an
    /// error; this server's structured `{"error": {...}}` body parses
    /// fine as JSON, so the real message never reached the report). Only
    /// the two small template/config files are needed here, not the
    /// ~38GB of real weights.
    #[test]
    fn renders_the_real_gpt_oss_template_without_error() {
        if !std::path::Path::new("models/gpt-oss-20b-BF16/chat_template.jinja").exists() {
            eprintln!("skipping: models/gpt-oss-20b-BF16/chat_template.jinja not present");
            return;
        }
        let tmpl = ChatTemplate::load("models/gpt-oss-20b-BF16").expect("chat_template.jinja fallback must be picked up");
        let out = tmpl.render(&single_turn(None, "hi"), false, None).expect("real gpt-oss template must render");
        assert!(out.contains("Current date:"), "expected a 'Current date:' line from strftime_now, got:\n{out}");
    }

    /// `strftime_now`'s own date math, independent of any template.
    #[test]
    fn strftime_now_formats_year_month_day() {
        let out = strftime_now("%Y-%m-%d");
        assert_eq!(out.len(), 10, "expected YYYY-MM-DD, got {out:?}");
        assert_eq!(&out[4..5], "-");
        assert_eq!(&out[7..8], "-");
    }

    /// `civil_from_days` against known reference dates (day 0 = epoch).
    #[test]
    fn civil_from_days_matches_known_reference_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19723), (2024, 1, 1));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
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
        let out = tmpl.render(&single_turn(Some("be terse"), "hello"), false, None).unwrap();
        assert_eq!(out, "<|im_start|>system\nbe terse<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn renders_without_a_system_turn() {
        let tmpl = ChatTemplate {
            source: "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}".to_string(),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        assert_eq!(tmpl.render(&single_turn(None, "hi"), false, None).unwrap(), "[user:hi]");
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
        assert_eq!(tmpl.render(&single_turn(None, "  role:payload  "), false, None).unwrap(), "payload");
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
        assert_eq!(tmpl.render(&single_turn(None, "hi"), true, None).unwrap(), "assistant<think></think>");
        assert_eq!(tmpl.render(&single_turn(None, "hi"), false, None).unwrap(), "assistant");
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
        assert_eq!(tmpl.render(&single_turn(None, "hi"), false, Some(&tools)).unwrap(), "get_weather:object:1;");
        assert_eq!(tmpl.render(&single_turn(None, "hi"), false, None).unwrap(), "NONE");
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

    #[test]
    fn renders_an_assistant_turn_and_a_tool_turn_in_order() {
        let tmpl = ChatTemplate {
            source: "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}".to_string(),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        let messages = vec![
            ChatMessage::User("what's the weather in Paris?".to_string()),
            ChatMessage::Assistant { content: Some("checking now".to_string()), tool_calls: Vec::new() },
            ChatMessage::Tool("sunny".to_string()),
            ChatMessage::User("thanks".to_string()),
        ];
        assert_eq!(
            tmpl.render(&messages, false, None).unwrap(),
            "[user:what's the weather in Paris?][assistant:checking now][tool:sunny][user:thanks]"
        );
    }

    /// An `Assistant` turn with no text, only a tool call. Mirrors how the
    /// real templates actually read it: guarded with `{% if
    /// message.content %}` before printing (never printed unconditionally
    /// -- real Jinja2 prints a `none` value as the literal string "None",
    /// which is exactly why every template tested guards it first rather
    /// than relying on it being blank), and `tool_calls[0].function.name`/
    /// `.arguments` reached through a nested `function` object, matching
    /// Qwen2.5/Qwen3's and Llama 3's real `chat_template` source.
    #[test]
    fn renders_an_assistant_tool_call_turn_with_no_text_content() {
        let tmpl = ChatTemplate {
            source: "[{% if messages[0].content %}{{ messages[0].content }}{% endif %}|{% for tc in messages[0].tool_calls %}{{ tc.function.name }}:{{ tc.function.arguments.city }}{% endfor %}]".to_string(),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        let arguments = json::parse(r#"{"city": "Paris"}"#).unwrap();
        let messages = vec![ChatMessage::Assistant { content: None, tool_calls: vec![ToolCall { name: "get_weather".to_string(), arguments }] }];
        assert_eq!(tmpl.render(&messages, false, None).unwrap(), "[|get_weather:Paris]");
    }

    /// The real reason `message_to_minijinja` builds an explicit map
    /// instead of using `context!` for every field unconditionally: Llama
    /// 3's actual template tests `'tool_calls' in message` (a dict-key
    /// membership check), not truthiness. A text-only assistant turn must
    /// render as plain text, not get misrouted into the "has tool_calls"
    /// branch just because the key happens to exist with an empty value.
    #[test]
    fn a_text_only_assistant_turn_does_not_trigger_the_tool_calls_in_message_branch() {
        let tmpl = ChatTemplate {
            source: "{% for m in messages %}{% if 'tool_calls' in m %}HAS_KEY{% else %}{{ m.content }}{% endif %}{% endfor %}".to_string(),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        let messages = vec![ChatMessage::Assistant { content: Some("plain answer".to_string()), tool_calls: Vec::new() }];
        assert_eq!(tmpl.render(&messages, false, None).unwrap(), "plain answer");
    }
}
