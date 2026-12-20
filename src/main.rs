//! quern: a pure inference engine for GPT-2-family models downloaded from
//! Hugging Face (gpt2, distilgpt2, ...), with no external dependencies.
//!
//!   quern --model-dir models/distilgpt2 "hello"
//!
//! See the README for how to download a model and the full pipeline
//! (BPE tokenization -> forward -> sampling).

mod bpe;
mod generate;
mod hw;
mod json;
mod model;
mod ops;
mod rng;
mod safetensors;

use std::env;

fn main() {
    let args = env::args().skip(1);
    generate::run(args);
}
