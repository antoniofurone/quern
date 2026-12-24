//! Minimal OpenAI-compatible HTTP server: `quern serve` (issue #6).
//!
//! Deliberately last on the roadmap (see README) and deliberately minimal
//! once picked up: one model loaded once at startup from `--model-dir`
//! (not per-request, not multiple models in one process), requests handled
//! one at a time on whichever thread `tiny_http` hands them to (no
//! batching -- issue #20 -- and no prefix/prompt caching across requests --
//! issue #21 -- both of which only make sense once real concurrent load
//! exists to measure against), and no streaming response (issue #56-style
//! `on_text` plumbing already supports it -- see `generate::complete` --
//! but `POST /v1/chat/completions` always waits for the full generation and
//! returns one JSON body).
//!
//! Only `POST /v1/chat/completions` and `GET /health` exist. The former
//! mirrors OpenAI's request/response shape closely enough for existing SDKs
//! and agent frameworks (Google ADK, LangChain/LangGraph, the raw OpenAI
//! SDK pointed at a custom `base_url`) to talk to it, with one deliberate
//! restriction: at most one `system` message and one `user` message --
//! `chat::ChatTemplate::render` itself only supports a single user turn
//! (see chat.rs), and multi-turn conversation state belongs with this same
//! issue's eventual follow-up (tracked against #20, since serving a real
//! conversation across requests is itself a concurrency/state question).
//! A request with any other shape (assistant turns, several user turns) is
//! rejected with a clear 400, not silently truncated to the last message.

use crate::chat::ChatTemplate;
use crate::generate::{self, CompletionRequest, LoadedModel, SamplingParams};
use crate::hw;
use crate::json;
use std::collections::HashMap;
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn usage() -> ! {
    eprintln!(
        "uso: quern serve --model-dir DIR [--port N] [--max-ram-pct N] [--quantize] [--threads N]\n\n\
         Avvia un server HTTP minimale compatibile con l'endpoint OpenAI\n\
         POST /v1/chat/completions (issue #6): un modello caricato una sola\n\
         volta all'avvio, richieste gestite in sequenza -- nessun batching\n\
         (issue #20) ne' prefix caching tra richieste (issue #21) ancora.\n\
         DIR deve pubblicare un vero chat_template in tokenizer_config.json\n\
         (una variante instruct/chat, non base -- vedi --chat, issue #54):\n\
         altrimenti il server si rifiuta di avviarsi con un errore chiaro.\n\n\
         GET /health risponde 200 {{\"status\":\"ok\"}} una volta che il\n\
         modello e' caricato.\n\n\
         --port N: porta di ascolto, su tutte le interfacce. Default 8080.\n\
         --max-ram-pct/--quantize/--threads: stesso significato della CLI\n\
         (vedi 'quern --help' / README), fissati una volta per l'intero\n\
         processo.\n\n\
         Corpo di POST /v1/chat/completions (JSON):\n\
         {{\n\
         \x20 \"model\": \"stringa libera, solo informativa -- un solo modello\n\
         \x20            per processo, quello di --model-dir\",\n\
         \x20 \"messages\": [ {{\"role\": \"system\", \"content\": \"...\"}},\n\
         \x20                {{\"role\": \"user\", \"content\": \"...\"}} ],\n\
         \x20 \"max_tokens\": 64, \"temperature\": 0.8, \"top_p\": 1.0, \"top_k\": 0,\n\
         \x20 \"frequency_penalty\": 0.0, \"presence_penalty\": 0.0, \"seed\": 42,\n\
         \x20 \"enable_thinking\": true,\n\
         \x20 \"tools\": [ ... stessa forma di --tools, issue #56 ... ]\n\
         }}\n\n\
         Al massimo un messaggio 'system' e un messaggio 'user' -- nessuna\n\
         cronologia multi-turno in questa versione (vedi sopra). Risponde con\n\
         la forma di OpenAI's chat.completion: choices[0].message (content, o\n\
         tool_calls se e' stata rilevata una tool call), finish_reason\n\
         ('stop'/'length'/'tool_calls'), usage.{{prompt,completion,total}}_tokens."
    );
    process::exit(1);
}

pub fn run(mut args: impl Iterator<Item = String>) {
    let mut model_dir: Option<String> = None;
    let mut port = 8080u16;
    let mut max_ram_pct = 50u8;
    let mut quantize = false;
    let mut threads = 0usize;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--model-dir" => model_dir = args.next(),
            "--port" => port = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--max-ram-pct" => max_ram_pct = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--quantize" => quantize = true,
            "--threads" => threads = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            _ => usage(),
        }
    }
    let model_dir = model_dir.unwrap_or_else(|| usage());
    if max_ram_pct == 0 || max_ram_pct > 100 {
        usage();
    }

    let threads = if threads == 0 { hw::cpu_threads().min(4) } else { threads };
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    tracing::info!(threads, "using thread(s) for matmul");
    tracing::info!(simd = hw::simd_tier(), gpu = hw::gpu_summary(), "hardware");

    let model = LoadedModel::load(&model_dir, max_ram_pct, quantize).unwrap_or_else(|e| {
        tracing::error!(error = %e, "errore caricamento modello");
        process::exit(1);
    });
    model.log_loaded();

    // Loaded once here, not per-request: `tokenizer_config.json` doesn't
    // change while the process is running, and failing fast on a base
    // (non-instruct) repo before accepting any connection is much clearer
    // than a per-request 500 once a client finally sends something.
    let template = ChatTemplate::load(&model_dir).unwrap_or_else(|| {
        tracing::error!(model_dir, "quern serve richiede un chat_template in tokenizer_config.json (serve una variante instruct/chat, non base -- vedi issue #54)");
        process::exit(1);
    });
    let stop_id = model.token_id_for(template.eos_token()).unwrap_or_else(|| model.eos_token_id());
    // Same real-generation discovery as the CLI's --chat --tools path
    // (issue #56): Llama 3's "builtin tool calling" ends a tool-call turn
    // on `<|eom_id|>`, not the family's usual `eos_token`. Resolved once
    // here (`None` for a family without this literal token, e.g.
    // Qwen2/Qwen3); applied per-request only when that request actually
    // passed `tools` (see `handle_request`).
    let eom_id = model.token_id_for("<|eom_id|>");
    let model_name = model_dir.trim_end_matches('/').rsplit('/').next().unwrap_or(&model_dir).to_string();

    let server = tiny_http::Server::http(("0.0.0.0", port)).unwrap_or_else(|e| {
        tracing::error!(error = %e, port, "impossibile avviare il server HTTP");
        process::exit(1);
    });
    tracing::info!(port, model_dir, "quern serve in ascolto");

    for request in server.incoming_requests() {
        let method = request.method().to_string();
        let url = request.url().to_string();
        let started = Instant::now();
        let status = handle_request(request, &model, &template, stop_id, eom_id, &model_name);
        tracing::info!(method, url, status, elapsed_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0, "richiesta gestita");
    }
}

/// One incoming `tiny_http::Request`, fully handled (body read, routed,
/// responded to) before returning. Takes `request` by value since
/// `Request::respond` consumes it; returns the HTTP status actually sent,
/// only so the caller can log it (this function already sent the real
/// response -- the return value is not itself a response).
fn handle_request(request: tiny_http::Request, model: &LoadedModel, template: &ChatTemplate, stop_id: u32, eom_id: Option<u32>, model_name: &str) -> u16 {
    if request.method() == &tiny_http::Method::Get && request.url() == "/health" {
        let mut status = HashMap::new();
        status.insert("status".to_string(), json::Value::Str("ok".to_string()));
        respond(request, 200, &json::Value::Obj(status))
    } else if request.method() == &tiny_http::Method::Post && request.url() == "/v1/chat/completions" {
        handle_chat_completions(request, model, template, stop_id, eom_id, model_name)
    } else {
        respond_error(request, 404, "non trovato: solo POST /v1/chat/completions e GET /health sono supportati")
    }
}

fn handle_chat_completions(mut request: tiny_http::Request, model: &LoadedModel, template: &ChatTemplate, stop_id: u32, eom_id: Option<u32>, model_name: &str) -> u16 {
    let mut body = String::new();
    if let Err(e) = request.as_reader().read_to_string(&mut body) {
        return respond_error(request, 400, &format!("lettura del body fallita: {e}"));
    }

    let parsed = match json::parse(&body) {
        Ok(v) => v,
        Err(e) => return respond_error(request, 400, &format!("body non e' JSON valido: {e}")),
    };

    let chat_req = match parse_chat_request(&parsed) {
        Ok(r) => r,
        Err(e) => return respond_error(request, 400, &e),
    };

    let rendered = match template.render(chat_req.system.as_deref(), &chat_req.user, chat_req.disable_thinking, chat_req.tools.as_ref()) {
        Ok(r) => r,
        Err(e) => return respond_error(request, 400, &format!("rendering del chat template fallito: {e}")),
    };

    let toks = model.encode_chat(&rendered);
    if toks.is_empty() {
        return respond_error(request, 400, "messaggio utente vuoto dopo il rendering del chat template");
    }

    let tool_stop_id = if chat_req.tools.is_some() { eom_id } else { None };
    let detect_tools = chat_req.tools.is_some();
    let req = CompletionRequest { toks, stop_id, tool_stop_id, seed: chat_req.seed, max_new: chat_req.max_tokens, sampling: &chat_req.sampling, detect_tools };
    let result = generate::complete(model, req, |_| {});

    let response_model = chat_req.model.as_deref().unwrap_or(model_name);
    respond(request, 200, &completion_response(response_model, &result))
}

/// A parsed, validated `POST /v1/chat/completions` request body. Building
/// this separately from `handle_chat_completions` keeps the JSON-shape
/// logic (easy to unit test with hand-built `json::Value`s, no model
/// needed) apart from the HTTP/model-calling plumbing around it.
struct ChatRequest {
    model: Option<String>,
    system: Option<String>,
    user: String,
    max_tokens: usize,
    seed: u64,
    sampling: SamplingParams,
    disable_thinking: bool,
    tools: Option<json::Value>,
}

/// At most one `system` message and one `user` message; anything else
/// (an `assistant` turn, a second `user` turn, an unknown role) is
/// rejected rather than silently dropped or collapsed, since this
/// version's `ChatTemplate::render` only ever builds a single-user-turn
/// prompt (see chat.rs) -- accepting a longer `messages` array here would
/// quietly throw away conversation history instead of erroring loudly.
fn parse_chat_request(body: &json::Value) -> Result<ChatRequest, String> {
    let messages = body.get("messages").and_then(json::Value::as_arr).ok_or("'messages' mancante o non e' un array")?;
    if messages.is_empty() {
        return Err("'messages' e' vuoto".to_string());
    }

    let mut system: Option<String> = None;
    let mut user: Option<String> = None;
    for m in messages {
        let role = m.get("role").and_then(json::Value::as_str).ok_or("ogni messaggio deve avere un campo 'role' stringa")?;
        let content = m.get("content").and_then(json::Value::as_str).ok_or("ogni messaggio deve avere un campo 'content' stringa")?;
        match role {
            "system" if system.is_none() => system = Some(content.to_string()),
            "system" => return Err("al massimo un messaggio 'system' e' supportato in questa versione".to_string()),
            "user" if user.is_none() => user = Some(content.to_string()),
            "user" => return Err("al massimo un messaggio 'user' e' supportato in questa versione -- nessuna cronologia multi-turno (vedi issue #6/#20)".to_string()),
            other => return Err(format!("role '{other}' non supportato in questa versione (solo 'system'/'user')")),
        }
    }
    let user = user.ok_or("almeno un messaggio con role 'user' e' richiesto")?;

    let tools = match body.get("tools") {
        None => None,
        Some(t) => {
            let items = t.as_arr().ok_or("'tools' deve essere un array JSON")?;
            Some(json::Value::Arr(items.iter().map(normalize_tool_def).collect()))
        }
    };

    Ok(ChatRequest {
        model: body.get("model").and_then(json::Value::as_str).map(str::to_string),
        system,
        user,
        max_tokens: body.get("max_tokens").and_then(json::Value::as_usize).unwrap_or(64),
        seed: body.get("seed").and_then(json::Value::as_f64).map(|n| n as u64).unwrap_or(42),
        sampling: SamplingParams {
            temp: body.get("temperature").and_then(json::Value::as_f64).map(|n| n as f32).unwrap_or(0.8),
            top_k: body.get("top_k").and_then(json::Value::as_usize).unwrap_or(0),
            top_p: body.get("top_p").and_then(json::Value::as_f64).map(|n| n as f32).unwrap_or(1.0),
            frequency_penalty: body.get("frequency_penalty").and_then(json::Value::as_f64).map(|n| n as f32).unwrap_or(0.0),
            presence_penalty: body.get("presence_penalty").and_then(json::Value::as_f64).map(|n| n as f32).unwrap_or(0.0),
        },
        // Mirrors --no-think/`enable_thinking` (chat.rs, issue #54): absent
        // (the common case -- most requests won't mention thinking at all)
        // must mean "let the template decide" (its own default, usually
        // on), the same as a request that never sends this field at all --
        // only an explicit `false` disables it.
        disable_thinking: matches!(body.get("enable_thinking"), Some(json::Value::Bool(false))),
        tools,
    })
}

/// Unwraps one tool definition from OpenAI's actual wire shape
/// (`{"type": "function", "function": {"name", "description",
/// "parameters"}}` -- what every real client sends: the OpenAI SDK,
/// LangChain/LangGraph, Google ADK) down to the flat shape
/// (`{"name", "description", "parameters"}`) that Hugging Face's own
/// `apply_chat_template(tools=...)` convention documents, and that the
/// real downloaded templates (Qwen2/Qwen3's ChatML, Llama 3's) are
/// actually written to iterate over -- confirmed the hard way, not from
/// either side's docs: feeding the wrapped shape straight through renders
/// fine (no Jinja error), but the model then echoes the wrapper back
/// verbatim (`{"function": {...}, "type": "function"}`) instead of making
/// a real call, because that's literally what it was shown as "the tool"
/// in its own prompt. Passed through unchanged if it's already flat (so a
/// caller that already knows the template's own shape, e.g. anything
/// ported from `--tools`, keeps working too).
fn normalize_tool_def(t: &json::Value) -> json::Value {
    match (t.get("type").and_then(json::Value::as_str), t.get("function")) {
        (Some("function"), Some(func)) => func.clone(),
        _ => t.clone(),
    }
}

/// Builds the OpenAI `chat.completion` response body for one finished
/// `generate::complete` call. A detected tool call (issue #56) replaces
/// `message.content` with `null` and a `tool_calls` array, matching
/// OpenAI's own shape (`function.arguments` is a JSON-encoded *string*,
/// not a nested object -- `json::to_string` on the already-parsed
/// `ToolCall::arguments` produces exactly that string) instead of inventing
/// a quern-specific shape agent frameworks wouldn't already know how to
/// parse.
fn completion_response(model_name: &str, result: &generate::CompletionResult) -> json::Value {
    let mut message = HashMap::new();
    message.insert("role".to_string(), json::Value::Str("assistant".to_string()));
    if let Some(call) = &result.tool_call {
        message.insert("content".to_string(), json::Value::Null);
        let mut function = HashMap::new();
        function.insert("name".to_string(), json::Value::Str(call.name.clone()));
        function.insert("arguments".to_string(), json::Value::Str(json::to_string(&call.arguments)));
        let mut tool_call = HashMap::new();
        tool_call.insert("id".to_string(), json::Value::Str(format!("call_{}", next_id())));
        tool_call.insert("type".to_string(), json::Value::Str("function".to_string()));
        tool_call.insert("function".to_string(), json::Value::Obj(function));
        message.insert("tool_calls".to_string(), json::Value::Arr(vec![json::Value::Obj(tool_call)]));
    } else {
        message.insert("content".to_string(), json::Value::Str(result.text.clone()));
    }

    let mut choice = HashMap::new();
    choice.insert("index".to_string(), json::Value::Num(0.0));
    choice.insert("message".to_string(), json::Value::Obj(message));
    choice.insert("finish_reason".to_string(), json::Value::Str(result.finish_reason.to_string()));

    let mut usage = HashMap::new();
    usage.insert("prompt_tokens".to_string(), json::Value::Num(result.prompt_tokens as f64));
    usage.insert("completion_tokens".to_string(), json::Value::Num(result.completion_tokens as f64));
    usage.insert("total_tokens".to_string(), json::Value::Num((result.prompt_tokens + result.completion_tokens) as f64));

    let mut root = HashMap::new();
    root.insert("id".to_string(), json::Value::Str(format!("chatcmpl-{}", next_id())));
    root.insert("object".to_string(), json::Value::Str("chat.completion".to_string()));
    root.insert("created".to_string(), json::Value::Num(SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as f64));
    root.insert("model".to_string(), json::Value::Str(model_name.to_string()));
    root.insert("choices".to_string(), json::Value::Arr(vec![json::Value::Obj(choice)]));
    root.insert("usage".to_string(), json::Value::Obj(usage));
    json::Value::Obj(root)
}

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A process-unique id for `chatcmpl-*`/`call_*` fields -- not meant to be
/// globally unique (no UUID dependency pulled in just for this), only
/// distinct within one `quern serve` run, which is all a client talking to
/// this one process needs.
fn next_id() -> u64 {
    REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed)
}

fn respond(request: tiny_http::Request, status: u16, body: &json::Value) -> u16 {
    let data = json::to_string(body);
    let header = tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).expect("static header is valid ASCII");
    let response = tiny_http::Response::from_string(data).with_status_code(status).with_header(header);
    request.respond(response).ok();
    status
}

/// Shapes an error the same way OpenAI's own API does
/// (`{"error": {"message": ..., "type": ...}}`), since that's the shape
/// clients built against that API already know how to surface.
fn respond_error(request: tiny_http::Request, status: u16, message: &str) -> u16 {
    let mut error = HashMap::new();
    error.insert("message".to_string(), json::Value::Str(message.to_string()));
    error.insert("type".to_string(), json::Value::Str("invalid_request_error".to_string()));
    let mut root = HashMap::new();
    root.insert("error".to_string(), json::Value::Obj(error));
    respond(request, status, &json::Value::Obj(root))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ToolCall;

    fn obj(pairs: Vec<(&str, json::Value)>) -> json::Value {
        json::Value::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    fn msg(role: &str, content: &str) -> json::Value {
        obj(vec![("role", json::Value::Str(role.to_string())), ("content", json::Value::Str(content.to_string()))])
    }

    #[test]
    fn parses_system_and_user_with_defaults() {
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("system", "be terse"), msg("user", "hi")]))]);
        let req = parse_chat_request(&body).unwrap();
        assert_eq!(req.system.as_deref(), Some("be terse"));
        assert_eq!(req.user, "hi");
        assert_eq!(req.max_tokens, 64);
        assert_eq!(req.seed, 42);
        assert_eq!(req.sampling.temp, 0.8);
        assert!(!req.disable_thinking);
        assert!(req.tools.is_none());
        assert!(req.model.is_none());
    }

    #[test]
    fn parses_user_only_without_a_system_message() {
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi")]))]);
        let req = parse_chat_request(&body).unwrap();
        assert!(req.system.is_none());
        assert_eq!(req.user, "hi");
    }

    #[test]
    fn rejects_missing_messages() {
        let body = obj(vec![]);
        assert!(parse_chat_request(&body).is_err());
    }

    #[test]
    fn rejects_empty_messages() {
        let body = obj(vec![("messages", json::Value::Arr(vec![]))]);
        assert!(parse_chat_request(&body).is_err());
    }

    #[test]
    fn rejects_a_second_user_turn_instead_of_silently_dropping_history() {
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "first"), msg("user", "second")]))]);
        match parse_chat_request(&body) {
            Err(e) => assert!(e.contains("nessuna cronologia multi-turno") || e.contains("al massimo un messaggio 'user'")),
            Ok(_) => panic!("a second user turn should have been rejected"),
        }
    }

    #[test]
    fn rejects_an_assistant_turn() {
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi"), msg("assistant", "hello")]))]);
        assert!(parse_chat_request(&body).is_err());
    }

    #[test]
    fn rejects_messages_without_a_user_turn() {
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("system", "be terse")]))]);
        assert!(parse_chat_request(&body).is_err());
    }

    #[test]
    fn reads_overridden_sampling_and_control_fields() {
        let body = obj(vec![
            ("messages", json::Value::Arr(vec![msg("user", "hi")])),
            ("model", json::Value::Str("whatever".to_string())),
            ("max_tokens", json::Value::Num(10.0)),
            ("seed", json::Value::Num(7.0)),
            ("temperature", json::Value::Num(0.0)),
            ("top_p", json::Value::Num(0.5)),
            ("top_k", json::Value::Num(40.0)),
            ("frequency_penalty", json::Value::Num(0.2)),
            ("presence_penalty", json::Value::Num(0.1)),
            ("enable_thinking", json::Value::Bool(false)),
        ]);
        let req = parse_chat_request(&body).unwrap();
        assert_eq!(req.model.as_deref(), Some("whatever"));
        assert_eq!(req.max_tokens, 10);
        assert_eq!(req.seed, 7);
        assert_eq!(req.sampling.temp, 0.0);
        assert_eq!(req.sampling.top_p, 0.5);
        assert_eq!(req.sampling.top_k, 40);
        assert_eq!(req.sampling.frequency_penalty, 0.2);
        assert_eq!(req.sampling.presence_penalty, 0.1);
        assert!(req.disable_thinking);
    }

    #[test]
    fn enable_thinking_true_does_not_disable_thinking() {
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi")])), ("enable_thinking", json::Value::Bool(true))]);
        assert!(!parse_chat_request(&body).unwrap().disable_thinking);
    }

    #[test]
    fn accepts_a_tools_array_and_rejects_a_non_array_tools_field() {
        let with_tools = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi")])), ("tools", json::Value::Arr(vec![]))]);
        assert!(parse_chat_request(&with_tools).unwrap().tools.is_some());

        let bad_tools = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi")])), ("tools", json::Value::Str("nope".to_string()))]);
        assert!(parse_chat_request(&bad_tools).is_err());
    }

    #[test]
    fn unwraps_openais_type_function_wrapper_down_to_the_flat_hf_shape() {
        let flat = obj(vec![("name", json::Value::Str("get_weather".to_string()))]);
        let wrapped = obj(vec![("type", json::Value::Str("function".to_string())), ("function", flat.clone())]);
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi")])), ("tools", json::Value::Arr(vec![wrapped]))]);
        let tools = parse_chat_request(&body).unwrap().tools.unwrap();
        let normalized = &tools.as_arr().unwrap()[0];
        assert_eq!(normalized.get("name").and_then(json::Value::as_str), Some("get_weather"));
        assert!(normalized.get("type").is_none(), "the OpenAI wrapper fields should not leak into the template's own tools variable");
    }

    #[test]
    fn leaves_an_already_flat_tool_def_unchanged() {
        let flat = obj(vec![("name", json::Value::Str("get_weather".to_string()))]);
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi")])), ("tools", json::Value::Arr(vec![flat]))]);
        let tools = parse_chat_request(&body).unwrap().tools.unwrap();
        assert_eq!(tools.as_arr().unwrap()[0].get("name").and_then(json::Value::as_str), Some("get_weather"));
    }

    #[test]
    fn completion_response_has_the_openai_chat_completion_shape() {
        let result = generate::CompletionResult { text: "hello there".to_string(), finish_reason: "stop", tool_call: None, prompt_tokens: 5, completion_tokens: 2 };
        let resp = completion_response("my-model", &result);
        assert_eq!(resp.get("object").and_then(json::Value::as_str), Some("chat.completion"));
        assert_eq!(resp.get("model").and_then(json::Value::as_str), Some("my-model"));
        let choice = &resp.get("choices").and_then(json::Value::as_arr).unwrap()[0];
        assert_eq!(choice.get("finish_reason").and_then(json::Value::as_str), Some("stop"));
        let message = choice.get("message").unwrap();
        assert_eq!(message.get("role").and_then(json::Value::as_str), Some("assistant"));
        assert_eq!(message.get("content").and_then(json::Value::as_str), Some("hello there"));
        assert!(message.get("tool_calls").is_none());
        let usage = resp.get("usage").unwrap();
        assert_eq!(usage.get("prompt_tokens").and_then(json::Value::as_usize), Some(5));
        assert_eq!(usage.get("completion_tokens").and_then(json::Value::as_usize), Some(2));
        assert_eq!(usage.get("total_tokens").and_then(json::Value::as_usize), Some(7));
    }

    #[test]
    fn completion_response_with_a_tool_call_has_null_content_and_a_tool_calls_array() {
        let result = generate::CompletionResult {
            text: "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>".to_string(),
            finish_reason: "tool_calls",
            tool_call: Some(ToolCall { name: "get_weather".to_string(), arguments: json::parse(r#"{"city": "Paris"}"#).unwrap() }),
            prompt_tokens: 20,
            completion_tokens: 15,
        };
        let resp = completion_response("my-model", &result);
        let choice = &resp.get("choices").and_then(json::Value::as_arr).unwrap()[0];
        assert_eq!(choice.get("finish_reason").and_then(json::Value::as_str), Some("tool_calls"));
        let message = choice.get("message").unwrap();
        assert!(matches!(message.get("content"), Some(json::Value::Null)));
        let tool_calls = message.get("tool_calls").and_then(json::Value::as_arr).unwrap();
        assert_eq!(tool_calls.len(), 1);
        let function = tool_calls[0].get("function").unwrap();
        assert_eq!(function.get("name").and_then(json::Value::as_str), Some("get_weather"));
        // `arguments` must be a JSON-encoded *string* (OpenAI's own shape),
        // not a nested object -- re-parsing it must get the original data back.
        let args_str = function.get("arguments").and_then(json::Value::as_str).unwrap();
        let reparsed = json::parse(args_str).unwrap();
        assert_eq!(reparsed.get("city").and_then(json::Value::as_str), Some("Paris"));
    }
}
