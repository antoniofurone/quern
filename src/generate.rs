//! The executable's only mode: loads a GPT-2 model downloaded from
//! Hugging Face (see `scripts/fetch_hf_model.py`) and generates text
//! autoregressively starting from a prompt.

use crate::hw;
use crate::model::Gpt2Model;
use crate::ops::softmax;
use crate::rng::Rng;
use std::process;
use std::time::Instant;

/// Samples the next token from the logits. temp <= 0 => greedy (argmax,
/// deterministic); otherwise softmax with temperature and cumulative-sum sampling.
fn sample(logits: &[f32], temp: f32, rng: &mut Rng) -> usize {
    if temp <= 0.0 {
        return logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
    }
    let mut p: Vec<f32> = logits.iter().map(|l| l / temp).collect();
    softmax(&mut p);
    let mut r = rng.uniform();
    for (i, w) in p.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i;
        }
    }
    p.len() - 1 // fallback for floating-point rounding
}

fn usage() -> ! {
    eprintln!(
        "uso: quern --model-dir DIR [--seed N] [--temp X] [--max N] [--max-ram-pct N]\n\
         [--threads N] \"prompt\"\n\n\
         DIR deve contenere config.json, vocab.json, merges.txt, model.safetensors\n\
         (vedi scripts/fetch_hf_model.py per scaricarli da Hugging Face).\n\n\
         --max-ram-pct N: percentuale (1-100) della RAM disponibile usabile per i pesi\n\
         del modello; oltre quella soglia model.safetensors viene mappato in memoria\n\
         (mmap) invece che letto per intero. Default 50.\n\n\
         --threads N: thread usati per parallelizzare matmul. Default 0 (auto:\n\
         min(core rilevati, 4) -- oltre 4-6 thread le prestazioni peggiorano sui\n\
         modelli piccoli, vedi README; con modelli piu' grandi puo' convenire un\n\
         valore piu' alto)."
    );
    process::exit(1);
}

pub fn run(mut args: impl Iterator<Item = String>) {
    let mut seed = 42u64;
    let mut temp = 0.8f32;
    let mut max_new = 64usize;
    let mut max_ram_pct = 50u8;
    let mut threads = 0usize;
    let mut model_dir: Option<String> = None;
    let mut prompt: Option<String> = None;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--seed" => seed = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--temp" => temp = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--max" => max_new = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--max-ram-pct" => max_ram_pct = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--threads" => threads = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--model-dir" => model_dir = args.next(),
            _ => prompt = Some(a),
        }
    }
    let model_dir = model_dir.unwrap_or_else(|| usage());
    let prompt = prompt.unwrap_or_else(|| usage());
    if max_ram_pct == 0 || max_ram_pct > 100 {
        usage();
    }

    // Auto default is capped, not simply "use every detected core": measured
    // on distilgpt2, matmul throughput peaks around 2-4 threads and then
    // *drops* (13s instead of 9s at 14 threads on a 14-core machine) once
    // per-call parallel dispatch overhead outweighs the actual work. Bigger
    // models may well benefit from more; override with --threads to try.
    let threads = if threads == 0 { hw::cpu_threads().min(4) } else { threads };
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    tracing::info!(threads, "using thread(s) for matmul");

    let (model, bpe) = Gpt2Model::load(&model_dir, max_ram_pct).unwrap_or_else(|e| {
        tracing::error!(error = %e, "errore caricamento modello");
        process::exit(1);
    });
    tracing::info!(
        layers = model.cfg.layers,
        d = model.cfg.d,
        heads = model.cfg.heads,
        vocab = model.cfg.vocab,
        ctx = model.cfg.ctx,
        "model loaded"
    );

    let mut toks: Vec<usize> = bpe.encode(&prompt).into_iter().map(|id| id as usize).collect();
    if toks.is_empty() {
        toks = bpe.encode(" ").into_iter().map(|id| id as usize).collect();
    }
    if toks.len() > model.cfg.ctx {
        toks = toks[toks.len() - model.cfg.ctx..].to_vec();
    }
    let start = toks.len(); // from here on these are generated tokens, not the prompt
    let mut rng = Rng::new(seed);
    let mut cache = model.new_cache();

    // `window` mirrors exactly what's in `cache`: cache position i holds the
    // K/V of window[i]. `toks` instead is the full output (prompt +
    // generated), never truncated, used only to decode the final text.
    let mut window = toks.clone();
    let prefill_start = Instant::now();
    let mut logits = model.forward(&window, 0, &mut cache); // prefill
    let prefill_ms = (prefill_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    let prefill_tokens = window.len();

    // Autoregressive generation with a sliding KV cache: most steps run the
    // forward pass on just the token that was just generated, reusing the
    // cached K/V. GPT-2's positions are a learned table of `n_positions`
    // rows, so once `window` is full we can't just keep appending — instead
    // we drop its oldest half and recompute the cache for what's kept,
    // rebasing positions to start again at 0. That recompute is O(window),
    // but it only happens once every ~ctx/2 tokens, so the amortized
    // per-token cost stays low; the trade-off is that the model gradually
    // loses visibility into the oldest half of the discarded context.
    let decode_start = Instant::now();
    for i in 0..max_new {
        let next = sample(&logits, temp, &mut rng);
        if next as u32 == model.cfg.eos_token_id {
            break;
        }
        toks.push(next);
        if i + 1 == max_new {
            break;
        }

        if window.len() >= model.cfg.ctx {
            let drop_n = (window.len() / 2).max(1);
            window.drain(0..drop_n);
            cache = model.new_cache();
            model.forward(&window, 0, &mut cache);
        }
        let pos = window.len();
        window.push(next);
        logits = model.forward(&[next], pos, &mut cache);
    }
    // decode_ms also includes any sliding-window cache rebuild that happened
    // during the loop (see above) -- a deliberate approximation, not kept
    // separate, to keep this one metrics log rather than several.
    let decode_ms = (decode_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    let generated: Vec<u32> = toks[start..].iter().map(|&t| t as u32).collect();
    tracing::info!(
        prefill_tokens,
        prefill_ms,
        prefill_tokens_per_sec = ((prefill_tokens as f64 / (prefill_ms / 1000.0).max(1e-6)) * 100.0).round() / 100.0,
        decode_tokens = generated.len(),
        decode_ms,
        decode_tokens_per_sec = ((generated.len() as f64 / (decode_ms / 1000.0).max(1e-6)) * 100.0).round() / 100.0,
        context_len = window.len(),
        "generation complete"
    );
    println!("{}", bpe.decode(&generated));
}
