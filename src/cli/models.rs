//! `quern models`: lists and removes models downloaded under `models/` (or
//! `--models-dir DIR`). There's no separate registry file to keep in sync --
//! a downloaded model is just a folder, so the "registry" is the filesystem
//! itself, read fresh on every call.

use crate::json;
use std::fs;
use std::io::{self, Write};
use std::process;

const DEFAULT_MODELS_DIR: &str = "models";

fn usage() -> ! {
    eprint!(
        "uso: quern models <list|rm> [--models-dir DIR]\n\
         \n\
         sottocomandi:\n\
         \x20\x20list              elenca i modelli scaricati, con spazio su disco e,\n\
         \x20\x20                  se config.json e' leggibile, le dimensioni del modello\n\
         \x20\x20rm NOME [--yes]   rimuove models/NOME (chiede conferma senza --yes)\n\
         \n\
         --models-dir DIR    cartella radice dei modelli scaricati (default: {DEFAULT_MODELS_DIR})\n"
    );
    process::exit(1);
}

/// Parses `--models-dir DIR` out of the remaining args, in any position.
/// Unknown args are collected into the returned `Vec` for the caller to
/// interpret (e.g. `rm`'s model name, or `rm`'s `--yes` flag).
fn parse_models_dir(args: impl Iterator<Item = String>) -> (String, Vec<String>) {
    let mut models_dir = DEFAULT_MODELS_DIR.to_string();
    let mut rest = Vec::new();
    let mut args = args.peekable();
    while let Some(a) = args.next() {
        if a == "--models-dir" {
            models_dir = args.next().unwrap_or_else(|| usage());
        } else {
            rest.push(a);
        }
    }
    (models_dir, rest)
}

pub fn run(args: impl Iterator<Item = String>) {
    let mut args = args.peekable();
    match args.next().as_deref() {
        Some("list") => {
            let (models_dir, _) = parse_models_dir(args);
            list(&models_dir);
        }
        Some("rm") => {
            let (models_dir, rest) = parse_models_dir(args);
            let mut name = None;
            let mut yes = false;
            for a in rest {
                if a == "--yes" {
                    yes = true;
                } else if name.is_none() {
                    name = Some(a);
                } else {
                    usage();
                }
            }
            let name = name.unwrap_or_else(|| usage());
            remove(&models_dir, &name, yes);
        }
        _ => usage(),
    }
}

/// Bytes -> a human-readable string (KB/MB/GB, binary/1024-based, one
/// decimal place), matching what someone would see from e.g. `du -h`.
fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut size = bytes as f64;
    let mut unit = 0;
    while size >= 1024.0 && unit < UNITS.len() - 1 {
        size /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} {}", UNITS[0])
    } else {
        format!("{size:.1} {}", UNITS[unit])
    }
}

/// Sums the size of every regular file directly or transitively under
/// `dir`. Unreadable entries (permission errors, races) are skipped rather
/// than failing the whole listing -- this is a display convenience, not
/// something anything else depends on being exact.
fn dir_size_bytes(dir: &std::path::Path) -> u64 {
    let mut total = 0;
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else { continue };
        if file_type.is_dir() {
            total += dir_size_bytes(&entry.path());
        } else if let Ok(meta) = entry.metadata() {
            total += meta.len();
        }
    }
    total
}

/// A one-line architecture summary read straight from `config.json`, in the
/// same field order/naming as the "model loaded" startup log (see
/// `generate.rs`) -- `None` if the folder has no readable/parseable
/// `config.json` (e.g. an incomplete download).
/// Reads the handful of config.json fields that matter for a one-line
/// architecture summary. Two naming conventions exist across the families
/// `quern` supports: GPT-2's own older field names (`n_layer`/`n_embd`/
/// `n_head`/`n_positions`/`n_ctx`), and the newer convention Gemma, Qwen2
/// and Llama 3.2 all share (`num_hidden_layers`/`hidden_size`/
/// `num_attention_heads`/`max_position_embeddings`) -- see each family's
/// own `load()` in `model.rs`/`gemma.rs`/`qwen2.rs`/`llama.rs`, which this
/// mirrors rather than duplicates by accident. `vocab_size` happens to be
/// spelled the same way in both conventions already.
fn architecture_summary(model_dir: &std::path::Path) -> Option<String> {
    let config_src = fs::read_to_string(model_dir.join("config.json")).ok()?;
    let config = json::parse(&config_src).ok()?;
    let get_usize = |key: &str| config.get(key).and_then(json::Value::as_usize);
    let layers = get_usize("n_layer").or_else(|| get_usize("num_hidden_layers"))?;
    let d = get_usize("n_embd").or_else(|| get_usize("hidden_size"))?;
    let heads = get_usize("n_head").or_else(|| get_usize("num_attention_heads"))?;
    let vocab = get_usize("vocab_size")?;
    let ctx = get_usize("n_positions")
        .or_else(|| get_usize("n_ctx"))
        .or_else(|| get_usize("max_position_embeddings"))?;
    Some(format!("{layers} layer, d={d}, {heads} head, vocab={vocab}, ctx={ctx}"))
}

fn list(models_dir: &str) {
    let dir = std::path::Path::new(models_dir);
    let Ok(entries) = fs::read_dir(dir) else {
        println!("nessun modello trovato ({models_dir} non esiste)");
        return;
    };
    let mut names: Vec<_> = entries
        .flatten()
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();

    if names.is_empty() {
        println!("nessun modello trovato in {models_dir}");
        return;
    }

    for name in names {
        let model_dir = dir.join(&name);
        let size = human_size(dir_size_bytes(&model_dir));
        match architecture_summary(&model_dir) {
            Some(arch) => println!("{name:<20} {size:>10}   {arch}"),
            None => println!("{name:<20} {size:>10}   (config.json illeggibile o mancante)"),
        }
    }
}

fn remove(models_dir: &str, name: &str, yes: bool) {
    let target = std::path::Path::new(models_dir).join(name);
    if !target.is_dir() {
        eprintln!("{}: non trovato", target.display());
        process::exit(1);
    }
    if !yes {
        print!("rimuovere {} ({})? [y/N] ", target.display(), human_size(dir_size_bytes(&target)));
        io::stdout().flush().ok();
        let mut answer = String::new();
        io::stdin().read_line(&mut answer).ok();
        if !matches!(answer.trim().to_lowercase().as_str(), "y" | "yes") {
            println!("annullato");
            return;
        }
    }
    if let Err(e) = fs::remove_dir_all(&target) {
        eprintln!("{}: {e}", target.display());
        process::exit(1);
    }
    println!("rimosso {}", target.display());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;

    #[test]
    fn human_size_picks_the_right_unit() {
        assert_eq!(human_size(0), "0 B");
        assert_eq!(human_size(512), "512 B");
        assert_eq!(human_size(1536), "1.5 KB");
        assert_eq!(human_size(338 * 1024 * 1024), "338.0 MB");
    }

    fn write_file(path: &std::path::Path, contents: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        File::create(path).unwrap().write_all(contents).unwrap();
    }

    #[test]
    fn dir_size_bytes_sums_nested_files() {
        let tmp = std::env::temp_dir().join(format!("quern-test-dirsize-{}", std::process::id()));
        write_file(&tmp.join("a.txt"), &[0u8; 10]);
        write_file(&tmp.join("sub/b.txt"), &[0u8; 20]);
        assert_eq!(dir_size_bytes(&tmp), 30);
        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn architecture_summary_reads_known_fields() {
        let tmp = std::env::temp_dir().join(format!("quern-test-arch-{}", std::process::id()));
        write_file(
            &tmp.join("config.json"),
            br#"{"n_layer":6,"n_embd":768,"n_head":12,"vocab_size":50257,"n_positions":1024}"#,
        );
        assert_eq!(architecture_summary(&tmp).unwrap(), "6 layer, d=768, 12 head, vocab=50257, ctx=1024");
        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn architecture_summary_reads_the_hf_field_names_gemma_qwen2_and_llama_share() {
        let tmp = std::env::temp_dir().join(format!("quern-test-arch-hf-{}", std::process::id()));
        write_file(
            &tmp.join("config.json"),
            br#"{"num_hidden_layers":24,"hidden_size":896,"num_attention_heads":14,
                  "vocab_size":151936,"max_position_embeddings":32768}"#,
        );
        assert_eq!(
            architecture_summary(&tmp).unwrap(),
            "24 layer, d=896, 14 head, vocab=151936, ctx=32768"
        );
        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn architecture_summary_is_none_without_config() {
        let tmp = std::env::temp_dir().join(format!("quern-test-noarch-{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        assert!(architecture_summary(&tmp).is_none());
        fs::remove_dir_all(&tmp).ok();
    }
}
