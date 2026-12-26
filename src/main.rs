//! quern: a pure inference engine for LLMs in `model.safetensors` format
//! (GPT-2, Gemma 1, Qwen2, Llama 3.2, Qwen3 today -- see
//! `generate::LoadedModel`).
//!
//!   quern --model-dir models/distilgpt2 "hello"
//!   quern models list
//!   quern serve --model-dir models/Qwen3-0.6B --port 8100
//!
//! See the README for how to download a model and the full pipeline
//! (BPE tokenization -> forward -> sampling).

mod bpe;
mod cache;
mod chat;
mod gemma;
mod generate;
mod gpu;
mod hw;
mod json;
mod llama;
mod model;
mod models;
mod ops;
mod qwen2;
mod qwen3;
mod rng;
mod safetensors;
mod server;
mod sp_bpe;

use std::env;

/// Sets up structured logging, always to stderr (stdout is reserved for the
/// generated text itself, see `generate::run` -- important when piping
/// output, e.g. from a container/job). Level is controlled by the standard
/// `RUST_LOG` env var (default `info`, same as today's always-on startup
/// messages). Format is human-readable by default; set `QUERN_LOG_FORMAT=json`
/// for line-delimited JSON, which is what a log aggregator running alongside
/// a container (Docker/Kubernetes log drivers, Cloud Run logging, etc.)
/// actually wants to index, instead of ANSI-colored text meant for a human
/// at a terminal.
fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_env("RUST_LOG").unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    if env::var("QUERN_LOG_FORMAT").as_deref() == Ok("json") {
        tracing_subscriber::fmt().with_env_filter(filter).json().with_writer(std::io::stderr).init();
    } else {
        tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();
    }
}

fn main() {
    init_logging();
    let mut args = env::args().skip(1).peekable();
    if args.peek().map(|a| a.as_str()) == Some("models") {
        args.next();
        models::run(args);
    } else if args.peek().map(|a| a.as_str()) == Some("serve") {
        args.next();
        server::run(args);
    } else {
        generate::run(args);
    }
}
