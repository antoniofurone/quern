//! Minimal OpenAI-compatible HTTP server: `quern serve` (issue #6).
//!
//! Deliberately last on the roadmap (see README) and deliberately minimal
//! once picked up: one model loaded once at startup from `--model-dir`
//! (not per-request, not multiple models in one process), and no streaming
//! response (issue #56-style `on_text` plumbing already supports it -- see
//! `generate::complete` -- but `POST /v1/chat/completions` always waits
//! for the full generation and returns one JSON body).
//!
//! Issue #20: up to `--max-concurrent` requests run at once, each on its
//! own OS thread calling `server.recv()` (the concurrent-server pattern
//! `tiny_http`'s own docs show -- see `serve_loop` below), sharing one
//! `Arc<LoadedModel>`/`Arc<ChatTemplate>`. This is safe with no locking at
//! all: every method either type exposes takes `&self` (model weights are
//! read-only after `LoadedModel::load`; `ChatTemplate::render` builds a
//! fresh `minijinja::Environment` on every call, never stores one), and
//! each request's own mutable state (`KvCache`, RNG, token counts -- see
//! `generate::complete`) lives on that request's thread's stack, never
//! shared. What this is *not* is the "ideally continuous/dynamic batching"
//! the issue also mentions: each concurrent request still runs its own
//! separate forward pass (they only share CPU time across `--threads`
//! rayon threads, same as sequential requests always did); merging
//! several sequences into one batched matmul is a materially bigger change
//! to `model.rs`/`ops.rs`'s forward pass, deferred to a new issue because
//! it is not needed to get real concurrent throughput out of multiple
//! requests, only to make each individual one cheaper under load.
//!
//! Issue #21: `--prefix-cache-entries` (default 16, `0` to disable) keeps
//! a per-process, in-memory `generate::PrefixCache` of recently prefilled
//! prompts, keyed by their exact tokens. A new request whose prompt starts
//! with one of those -- the common case being an ordinary multi-turn chat
//! resending its whole history each call (issue #60) -- only pays for a
//! forward pass on the tokens past that point. Deliberately not a shared
//! store: scaling `quern serve` horizontally means running more of these
//! processes behind a load balancer, each with its own independent cache
//! and no coordination between them -- a request landing on a process
//! that hasn't seen its prefix before just misses, which is always safe
//! (falls back to recomputing everything), never wrong.
//!
//! Only `POST /v1/chat/completions` and `GET /health` exist. The former
//! mirrors OpenAI's request/response shape closely enough for existing SDKs
//! and agent frameworks (Google ADK, LangChain/LangGraph, the raw OpenAI
//! SDK pointed at a custom `base_url`) to talk to it. Issue #60 extended
//! `chat::ChatTemplate::render` to take a full ordered conversation
//! (`&[ChatMessage]`), so `parse_messages` below walks a request's whole
//! `messages` array -- `system`/`user`/`assistant`/`tool` turns, in any
//! number and order a real template actually supports -- rather than
//! accepting only one system+user turn as the first version of this
//! server did. One restriction remains, inherited from every real
//! template tested (Llama 3's, Qwen2.5's, Qwen3's): a `system` message is
//! only recognized as the very first message, and at most once -- not
//! searched for anywhere in the list.
//!
//! `quern` still never executes a tool itself: a `tool`-role message's
//! `content` is whatever the caller already obtained by running it,
//! fed back as-is.

use crate::serve::chat::{ChatMessage, ChatTemplate, ToolCall};
use crate::generate::{self, Batcher, CompletionRequest, LoadedModel, PrefixCache, SamplingParams};
use crate::gpu;
use crate::hw;
use crate::json;
use std::collections::HashMap;
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How long `Batcher`'s coordinator thread waits, after the first
/// submission in a new batch, for others to join it before running alone
/// (see `generate::Batcher::spawn`'s own doc comment). Short enough that
/// a single in-flight request barely notices the wait (sub-millisecond
/// against decode steps that, per `docs/benchmarks/qwen3-moe-
/// qualification.md`, already run from tens of milliseconds to several
/// seconds each on this project's own tested hardware); long enough to
/// actually catch another request's step landing a moment later under
/// real concurrent load. Not exposed as a flag -- tune by changing this
/// constant and re-measuring, rather than adding a knob before there is
/// real evidence of a better value.
const CONTINUOUS_BATCHING_WINDOW: Duration = Duration::from_millis(2);

fn usage() -> ! {
    eprintln!(
        "uso: quern serve --model-dir DIR [--port N] [--max-ram-pct N] [--quantize] [--gpu] [--max-vram-pct N]\n\
         [--threads N] [--max-concurrent N] [--continuous-batching] [--prefix-cache-entries N]\n\n\
         Avvia un server HTTP minimale compatibile con l'endpoint OpenAI\n\
         POST /v1/chat/completions (issue #6): un modello caricato una sola\n\
         volta all'avvio, fino a --max-concurrent richieste gestite davvero\n\
         in parallelo, ciascuna sul proprio thread (issue #20); con\n\
         --continuous-batching, i passi di forward pass di piu' richieste\n\
         in corso vicine nel tempo vengono uniti in un'unica chiamata\n\
         batched invece di restare separati (issue #64) -- solo per Qwen3\n\
         oggi (dense e MoE), ogni altra famiglia ricade sul comportamento\n\
         di prima, una forward pass per richiesta. --prefix-cache-entries\n\
         N (issue #21) riusa il KV cache di un prompt gia' prefillato da\n\
         questo processo quando il prompt di una richiesta successiva\n\
         inizia con gli stessi identici token -- il caso comune e' una\n\
         chat multi-turno (issue #60): ogni richiesta rimanda l'intera\n\
         conversazione, e il suo prefisso era gia' stato messo in cache\n\
         dalla richiesta del turno precedente. Cache solo in memoria di\n\
         *questo* processo, nessuno store condiviso: con piu' istanze di\n\
         'quern serve' dietro un load balancer ciascuna ha la propria\n\
         cache indipendente, e una richiesta che finisce su un'istanza\n\
         che non ha mai visto quel prefisso e' solo un mancato colpo, mai\n\
         una risposta sbagliata. N e' quante conversazioni distinte\n\
         restano in cache (LRU oltre N), ciascuna con il costo in RAM di\n\
         un KvCache in piu' (vedi --max-concurrent sotto); 0 disabilita\n\
         il prefix caching. Default 16.\n\
         DIR deve pubblicare un vero chat_template in tokenizer_config.json\n\
         (una variante instruct/chat, non base -- vedi --chat, issue #54):\n\
         altrimenti il server si rifiuta di avviarsi con un errore chiaro.\n\n\
         GET /health risponde 200 {{\"status\":\"ok\"}} una volta che il\n\
         modello e' caricato.\n\n\
         --port N: porta di ascolto, su tutte le interfacce. Default 8080.\n\
         --max-ram-pct/--quantize/--gpu/--max-vram-pct/--threads: stesso\n\
         significato della CLI (vedi 'quern --help' / README), fissati una\n\
         volta per l'intero processo. --gpu e' supportato solo per Qwen2,\n\
         Llama 3.2 e Qwen3 per ora (issue #77/#85) -- non per GPT-2 o\n\
         Gemma 1 -- e ricade sulla CPU con un avviso nei log se il binario\n\
         non ha la feature 'gpu' o non c'e' un device CUDA reale. --max-vram-pct\n\
         (issue #96) limita la cache dei pesi caricati sulla GPU; nessun\n\
         effetto senza --gpu. --threads limita i thread rayon\n\
         usati per il matmul di *una* forward pass; --max-concurrent limita\n\
         quante richieste (e quindi quanti KvCache, cioe' quanta RAM\n\
         aggiuntiva) girano allo stesso tempo -- sono due manopole\n\
         indipendenti. Default 4.\n\n\
         Corpo di POST /v1/chat/completions (JSON):\n\
         {{\n\
         \x20 \"model\": \"stringa libera, solo informativa -- un solo modello\n\
         \x20            per processo, quello di --model-dir\",\n\
         \x20 \"messages\": [ {{\"role\": \"system\", \"content\": \"...\"}},\n\
         \x20                {{\"role\": \"user\", \"content\": \"...\"}},\n\
         \x20                {{\"role\": \"assistant\", \"content\": null,\n\
         \x20                 \"tool_calls\": [ {{\"id\": \"...\", \"type\": \"function\",\n\
         \x20                   \"function\": {{\"name\": \"...\", \"arguments\": \"{{...}}\"}} }} ] }},\n\
         \x20                {{\"role\": \"tool\", \"content\": \"...\"}},\n\
         \x20                {{\"role\": \"user\", \"content\": \"...\"}} ] (issue #60: any\n\
         \x20                ordering/number of turns a real template supports --\n\
         \x20                see below for the one restriction),\n\
         \x20 \"max_tokens\": 64, \"temperature\": 0.8, \"top_p\": 1.0, \"top_k\": 0,\n\
         \x20 \"frequency_penalty\": 0.0, \"presence_penalty\": 0.0, \"seed\": 42,\n\
         \x20 \"enable_thinking\": true,\n\
         \x20 \"tools\": [ ... stessa forma di --tools, issue #56 ... ]\n\
         }}\n\n\
         Un messaggio 'system' e' riconosciuto solo se e' il primo della\n\
         lista, e al massimo una volta -- non cercato altrove (stesso\n\
         comportamento dei chat template reali testati). Risponde con la\n\
         forma di OpenAI's chat.completion: choices[0].message (content, o\n\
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
    let mut use_gpu = false;
    let mut max_vram_pct = gpu::DEFAULT_MAX_VRAM_PCT;
    let mut threads = 0usize;
    let mut max_concurrent = 4usize;
    let mut continuous_batching = false;
    let mut prefix_cache_entries = 16usize;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--model-dir" => model_dir = args.next(),
            "--port" => port = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--max-ram-pct" => max_ram_pct = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--quantize" => quantize = true,
            "--gpu" => use_gpu = true,
            "--max-vram-pct" => max_vram_pct = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--threads" => threads = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--max-concurrent" => max_concurrent = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--continuous-batching" => continuous_batching = true,
            "--prefix-cache-entries" => prefix_cache_entries = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            _ => usage(),
        }
    }
    let model_dir = model_dir.unwrap_or_else(|| usage());
    if max_ram_pct == 0 || max_ram_pct > 100 {
        usage();
    }
    if max_vram_pct == 0 || max_vram_pct > 100 {
        usage();
    }
    if max_concurrent == 0 {
        usage();
    }

    let threads = if threads == 0 { hw::cpu_threads().min(4) } else { threads };
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    tracing::info!(threads, "using thread(s) for matmul");
    tracing::info!(simd = hw::simd_tier(), gpu = hw::gpu_summary(), "hardware");

    let load_start = Instant::now();
    let model = LoadedModel::load(&model_dir, max_ram_pct, quantize, use_gpu, max_vram_pct).unwrap_or_else(|e| {
        tracing::error!(error = %e, "errore caricamento modello");
        process::exit(1);
    });
    // Same reasoning as generate.rs's equivalent line: separate from any
    // per-request timing, and worth knowing on its own for a large model.
    let load_ms = (load_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    tracing::info!(load_ms, "model weights loaded");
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
    tracing::info!(port, model_dir, max_concurrent, "quern serve in ascolto");

    // `Arc`, not a reference, because each extra worker below is a thread
    // of its own -- it needs to own a handle that outlives this function's
    // stack frame, not borrow from it. Cheap to share: nothing behind any
    // of these three is ever mutated after this point (see this module's
    // doc comment), so no `Mutex` is needed either -- `prefix_cache` is the
    // one exception, mutated by every request (issue #21), which is why
    // its own `Mutex` lives inside `PrefixCache` instead of wrapping it
    // here too.
    let server = Arc::new(server);
    let model = Arc::new(model);
    let template = Arc::new(template);
    let model_name = Arc::new(model_name);
    let prefix_cache = Arc::new(PrefixCache::new(prefix_cache_entries));

    // `None` unless `--continuous-batching` was passed (issue #64):
    // `Batcher::spawn` starts its own dedicated coordinator thread, which
    // only makes sense to pay for when something will actually use it.
    // `Batcher` itself is `Clone` (see its own doc comment for why, not
    // `Arc`), so every worker thread below gets its own clone of the
    // same `Some`/`None`.
    let batcher: Option<Batcher> = if continuous_batching { Some(Batcher::spawn(Arc::clone(&model), max_concurrent, CONTINUOUS_BATCHING_WINDOW)) } else { None };
    tracing::info!(continuous_batching, "batching dei passi di forward pass");
    tracing::info!(prefix_cache_entries, "prefix caching tra richieste");

    // One of the `max_concurrent` workers is this thread itself; the rest
    // are spawned here and joined at the bottom (which in practice never
    // returns -- `serve_loop` only exits if `server.recv()` itself starts
    // erroring, e.g. the listening socket died).
    let workers: Vec<_> = (1..max_concurrent)
        .map(|_| {
            let server = Arc::clone(&server);
            let model = Arc::clone(&model);
            let template = Arc::clone(&template);
            let model_name = Arc::clone(&model_name);
            let prefix_cache = Arc::clone(&prefix_cache);
            let batcher = batcher.clone();
            thread::spawn(move || serve_loop(&server, &model, &template, stop_id, eom_id, &model_name, batcher.as_ref(), &prefix_cache))
        })
        .collect();
    serve_loop(&server, &model, &template, stop_id, eom_id, &model_name, batcher.as_ref(), &prefix_cache);
    for w in workers {
        w.join().ok();
    }
}

/// Runs on every one of the `max_concurrent` worker threads `run` starts
/// (including its own thread, which runs this directly rather than
/// spawning one more). `server.recv()` is `tiny_http`'s own documented way
/// to let several threads pull requests off the same listening socket --
/// each call blocks until a request is ready, and `tiny_http` hands each
/// one to exactly one caller, so two threads never see the same request.
#[allow(clippy::too_many_arguments)]
fn serve_loop(
    server: &tiny_http::Server,
    model: &LoadedModel,
    template: &ChatTemplate,
    stop_id: u32,
    eom_id: Option<u32>,
    model_name: &str,
    batcher: Option<&Batcher>,
    prefix_cache: &PrefixCache,
) {
    loop {
        let request = match server.recv() {
            Ok(r) => r,
            Err(e) => {
                tracing::error!(error = %e, "errore ricezione richiesta, riprovo");
                continue;
            }
        };
        let method = request.method().to_string();
        let url = request.url().to_string();
        let started = Instant::now();
        let status = handle_request(request, model, template, stop_id, eom_id, model_name, batcher, prefix_cache);
        tracing::info!(method, url, status, elapsed_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0, "richiesta gestita");
    }
}

/// One incoming `tiny_http::Request`, fully handled (body read, routed,
/// responded to) before returning. Takes `request` by value since
/// `Request::respond` consumes it; returns the HTTP status actually sent,
/// only so the caller can log it (this function already sent the real
/// response -- the return value is not itself a response).
#[allow(clippy::too_many_arguments)]
fn handle_request(
    request: tiny_http::Request,
    model: &LoadedModel,
    template: &ChatTemplate,
    stop_id: u32,
    eom_id: Option<u32>,
    model_name: &str,
    batcher: Option<&Batcher>,
    prefix_cache: &PrefixCache,
) -> u16 {
    if request.method() == &tiny_http::Method::Get && request.url() == "/health" {
        let mut status = HashMap::new();
        status.insert("status".to_string(), json::Value::Str("ok".to_string()));
        respond(request, 200, &json::Value::Obj(status))
    } else if request.method() == &tiny_http::Method::Post && request.url() == "/v1/chat/completions" {
        handle_chat_completions(request, model, template, stop_id, eom_id, model_name, batcher, prefix_cache)
    } else {
        respond_error(request, 404, "non trovato: solo POST /v1/chat/completions e GET /health sono supportati")
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_completions(
    mut request: tiny_http::Request,
    model: &LoadedModel,
    template: &ChatTemplate,
    stop_id: u32,
    eom_id: Option<u32>,
    model_name: &str,
    batcher: Option<&Batcher>,
    prefix_cache: &PrefixCache,
) -> u16 {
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

    let rendered = match template.render(&chat_req.messages, chat_req.disable_thinking, chat_req.tools.as_ref()) {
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
    // The worker still owns the HTTP request if generation unwinds. Never
    // send the panic payload (which may contain request data) to the client.
    let completion = std::panic::catch_unwind(|| generate::complete(model, req, batcher, Some(prefix_cache), |_| {}));
    let result = match completion.unwrap_or(Err("generation panicked")) {
        Ok(result) => result,
        Err(reason) => {
            tracing::error!(reason, "generazione fallita");
            return respond_error(request, 500, "errore interno durante la generazione");
        }
    };

    let response_model = chat_req.model.as_deref().unwrap_or(model_name);
    respond(request, 200, &completion_response(response_model, &result))
}

/// A parsed, validated `POST /v1/chat/completions` request body. Building
/// this separately from `handle_chat_completions` keeps the JSON-shape
/// logic (easy to unit test with hand-built `json::Value`s, no model
/// needed) apart from the HTTP/model-calling plumbing around it.
struct ChatRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    max_tokens: usize,
    seed: u64,
    sampling: SamplingParams,
    disable_thinking: bool,
    tools: Option<json::Value>,
}

/// Walks a request's `messages` array into the ordered `Vec<ChatMessage>`
/// `ChatTemplate::render` needs (issue #60). A `system` message is only
/// accepted as the very first element, and at most once -- the same
/// restriction every real template tested (Llama 3's, Qwen2.5's, Qwen3's)
/// already imposes by reading `messages[0]['role']` directly rather than
/// searching for a system role anywhere in the list; rejecting it here
/// with a clear message is more useful than letting a misplaced system
/// turn render as a stray `user`/`assistant` turn instead. An unknown role
/// is rejected the same way, rather than silently dropped.
fn parse_messages(raw: &[json::Value]) -> Result<Vec<ChatMessage>, String> {
    if raw.is_empty() {
        return Err("'messages' e' vuoto".to_string());
    }
    let mut messages = Vec::with_capacity(raw.len());
    for (i, m) in raw.iter().enumerate() {
        let role = m.get("role").and_then(json::Value::as_str).ok_or("ogni messaggio deve avere un campo 'role' stringa")?;
        match role {
            "system" if i == 0 => {
                let content = m.get("content").and_then(json::Value::as_str).ok_or("il messaggio 'system' deve avere un campo 'content' stringa")?;
                messages.push(ChatMessage::System(content.to_string()));
            }
            "system" => return Err("un messaggio 'system' e' accettato solo come primo messaggio, e al massimo una volta".to_string()),
            "user" => {
                let content = m.get("content").and_then(json::Value::as_str).ok_or("ogni messaggio 'user' deve avere un campo 'content' stringa")?;
                messages.push(ChatMessage::User(content.to_string()));
            }
            "assistant" => {
                let content = m.get("content").and_then(json::Value::as_str).map(str::to_string);
                let tool_calls = match m.get("tool_calls") {
                    None => Vec::new(),
                    Some(v) => {
                        let items = v.as_arr().ok_or("'tool_calls' deve essere un array")?;
                        items.iter().map(parse_tool_call_from_request).collect::<Result<Vec<_>, _>>()?
                    }
                };
                if content.is_none() && tool_calls.is_empty() {
                    return Err("un messaggio 'assistant' deve avere 'content' o 'tool_calls'".to_string());
                }
                messages.push(ChatMessage::Assistant { content, tool_calls });
            }
            "tool" => {
                let content = m.get("content").and_then(json::Value::as_str).ok_or("ogni messaggio 'tool' deve avere un campo 'content' stringa")?;
                messages.push(ChatMessage::Tool(content.to_string()));
            }
            other => return Err(format!("role '{other}' non supportato (usare 'system'/'user'/'assistant'/'tool')")),
        }
    }
    Ok(messages)
}

/// Reads one element of an `assistant` message's `tool_calls` array back
/// into a `chat::ToolCall` -- the same type `detect_tool_call` produces
/// from a model's own output, reused here so both directions (parsing a
/// tool call out of a response, and replaying one back into a later
/// request) agree on one representation. `function.arguments` is read
/// either as a JSON-encoded string (OpenAI's real wire format) or, more
/// leniently, as an already-parsed object (some callers might not bother
/// re-encoding it) -- `id`/`type` are accepted and ignored: neither real
/// template tested correlates a tool call back to a specific `tool`
/// response by id (see this module's own doc comment).
fn parse_tool_call_from_request(v: &json::Value) -> Result<ToolCall, String> {
    let function = v.get("function").ok_or("ogni elemento di 'tool_calls' deve avere un campo 'function'")?;
    let name = function.get("name").and_then(json::Value::as_str).ok_or("'function.name' mancante o non e' una stringa")?.to_string();
    let arguments = match function.get("arguments") {
        Some(json::Value::Str(s)) => json::parse(s).map_err(|e| format!("'function.arguments' non e' JSON valido: {e}"))?,
        Some(other) => other.clone(),
        None => json::Value::Obj(Default::default()),
    };
    Ok(ToolCall { name, arguments })
}

fn parse_chat_request(body: &json::Value) -> Result<ChatRequest, String> {
    let raw_messages = body.get("messages").and_then(json::Value::as_arr).ok_or("'messages' mancante o non e' un array")?;
    let messages = parse_messages(raw_messages)?;

    let tools = match body.get("tools") {
        None => None,
        Some(t) => {
            let items = t.as_arr().ok_or("'tools' deve essere un array JSON")?;
            Some(json::Value::Arr(items.iter().map(normalize_tool_def).collect()))
        }
    };

    Ok(ChatRequest {
        model: body.get("model").and_then(json::Value::as_str).map(str::to_string),
        messages,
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
    // Issue #150: a quern-specific extension field, not part of OpenAI's
    // own shape -- `true` here is a caller's only way to find out the
    // context window filled up mid-generation and the oldest half of it
    // (possibly including the system prompt) had to be dropped to keep
    // going, since the response text itself still reads as a perfectly
    // coherent answer either way.
    root.insert("context_truncated".to_string(), json::Value::Bool(result.context_truncated));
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
    let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
    error.insert("type".to_string(), json::Value::Str(kind.to_string()));
    let mut root = HashMap::new();
    root.insert("error".to_string(), json::Value::Obj(error));
    respond(request, status, &json::Value::Obj(root))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::chat::ToolCall;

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
        assert_eq!(req.messages, vec![ChatMessage::System("be terse".to_string()), ChatMessage::User("hi".to_string())]);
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
        assert_eq!(req.messages, vec![ChatMessage::User("hi".to_string())]);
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

    /// Issue #60: a second `user` turn is no longer rejected -- it's an
    /// ordinary multi-turn conversation now that `ChatTemplate::render`
    /// takes the whole ordered list.
    #[test]
    fn accepts_a_full_multi_turn_conversation_in_order() {
        let body = obj(vec![(
            "messages",
            json::Value::Arr(vec![
                msg("system", "be terse"),
                msg("user", "what's the weather in Paris?"),
                msg("assistant", "checking now"),
                msg("tool", "sunny"),
                msg("user", "thanks"),
            ]),
        )]);
        let req = parse_chat_request(&body).unwrap();
        assert_eq!(
            req.messages,
            vec![
                ChatMessage::System("be terse".to_string()),
                ChatMessage::User("what's the weather in Paris?".to_string()),
                ChatMessage::Assistant { content: Some("checking now".to_string()), tool_calls: Vec::new() },
                ChatMessage::Tool("sunny".to_string()),
                ChatMessage::User("thanks".to_string()),
            ]
        );
    }

    /// A `system` message anywhere but first is rejected, matching every
    /// real template tested (`messages[0]['role'] == 'system'`, not a
    /// search for a system role anywhere in the list).
    #[test]
    fn rejects_a_system_message_that_is_not_first() {
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi"), msg("system", "be terse")]))]);
        assert!(parse_chat_request(&body).is_err());
    }

    #[test]
    fn rejects_a_second_system_message() {
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("system", "a"), msg("system", "b"), msg("user", "hi")]))]);
        assert!(parse_chat_request(&body).is_err());
    }

    #[test]
    fn rejects_an_unknown_role() {
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi"), msg("narrator", "once upon a time")]))]);
        assert!(parse_chat_request(&body).is_err());
    }

    #[test]
    fn rejects_an_assistant_turn_with_neither_content_nor_tool_calls() {
        let empty_assistant = obj(vec![("role", json::Value::Str("assistant".to_string()))]);
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "hi"), empty_assistant]))]);
        assert!(parse_chat_request(&body).is_err());
    }

    /// `function.arguments` as a JSON-encoded string -- OpenAI's actual
    /// wire format, and what every real client (the OpenAI SDK, LangChain,
    /// litellm/ADK) sends -- must come back as a parsed `json::Value`, not
    /// stay a string, so it round-trips the same way `detect_tool_call`'s
    /// own output does.
    #[test]
    fn parses_an_assistant_tool_calls_turn_with_json_encoded_string_arguments() {
        let tool_call = obj(vec![
            ("id", json::Value::Str("call_1".to_string())),
            ("type", json::Value::Str("function".to_string())),
            (
                "function",
                obj(vec![("name", json::Value::Str("get_weather".to_string())), ("arguments", json::Value::Str(r#"{"city":"Paris"}"#.to_string()))]),
            ),
        ]);
        let assistant = obj(vec![("role", json::Value::Str("assistant".to_string())), ("content", json::Value::Null), ("tool_calls", json::Value::Arr(vec![tool_call]))]);
        let body = obj(vec![("messages", json::Value::Arr(vec![msg("user", "weather in Paris?"), assistant]))]);
        let req = parse_chat_request(&body).unwrap();
        match &req.messages[1] {
            ChatMessage::Assistant { content, tool_calls } => {
                assert!(content.is_none());
                assert_eq!(tool_calls.len(), 1);
                assert_eq!(tool_calls[0].name, "get_weather");
                assert_eq!(tool_calls[0].arguments.get("city").and_then(json::Value::as_str), Some("Paris"));
            }
            other => panic!("expected an Assistant message, got something else: {other:?}"),
        }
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
        let result = generate::CompletionResult {
            text: "hello there".to_string(),
            finish_reason: "stop",
            tool_call: None,
            prompt_tokens: 5,
            completion_tokens: 2,
            context_truncated: false,
        };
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
        assert_eq!(resp.get("context_truncated"), Some(&json::Value::Bool(false)));
    }

    /// Issue #150: the field a caller's only way to find out the context
    /// window filled up mid-generation and the oldest half (possibly
    /// including the system prompt) was silently dropped to keep going.
    #[test]
    fn completion_response_surfaces_context_truncated() {
        let result = generate::CompletionResult {
            text: "hello there".to_string(),
            finish_reason: "length",
            tool_call: None,
            prompt_tokens: 500,
            completion_tokens: 1000,
            context_truncated: true,
        };
        let resp = completion_response("my-model", &result);
        assert_eq!(resp.get("context_truncated"), Some(&json::Value::Bool(true)));
    }

    #[test]
    fn completion_response_with_a_tool_call_has_null_content_and_a_tool_calls_array() {
        let result = generate::CompletionResult {
            text: "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>".to_string(),
            finish_reason: "tool_calls",
            tool_call: Some(ToolCall { name: "get_weather".to_string(), arguments: json::parse(r#"{"city": "Paris"}"#).unwrap() }),
            prompt_tokens: 20,
            completion_tokens: 15,
            context_truncated: false,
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
