#!/usr/bin/env python3
"""Repeatable prefill/decode throughput benchmark for `quern`, across
models, thread counts and `--quantize` on/off -- so performance claims
(e.g. the thread-count tuning in issue #5, the SIMD kernel in issue #11)
can be measured the same way every time instead of one-off `time ...` runs
in a shell that nobody else can repeat.

Adds no new instrumentation: `quern` already reports prefill/decode
throughput in its "generation complete" log line (see issue #10's
structured logging). This script just runs the already-built binary with
`QUERN_LOG_FORMAT=json` and reads that one line back out, for every
combination of model/thread-count/quantize requested.

Uses only the standard library: no dependency to install, consistent with
fetch_hf_model.py.

Usage:
    python3 scripts/bench.py
    python3 scripts/bench.py --models distilgpt2 Qwen2.5-0.5B --threads 1 4
    python3 scripts/bench.py --quantize off --csv /tmp/bench.csv
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Long enough to give prefill something real to chew on (the default
# --max 64 decode tokens alone wouldn't exercise prefill meaningfully).
DEFAULT_PROMPT = "The quick brown fox jumps over the lazy dog, and then runs away quickly into the forest. " * 20


def discover_models(models_dir: Path, only: list[str] | None) -> list[Path]:
    if not models_dir.is_dir():
        return []
    dirs = sorted(p for p in models_dir.iterdir() if p.is_dir() and (p / "config.json").exists())
    if only:
        wanted = set(only)
        dirs = [p for p in dirs if p.name in wanted]
    return dirs


def run_once(binary: str, model_dir: Path, threads: int, quantize: bool, max_tokens: int, prompt: str, seed: int, timeout: float) -> dict | None:
    cmd = [binary, "--model-dir", str(model_dir), "--seed", str(seed), "--temp", "0", "--max", str(max_tokens), "--threads", str(threads)]
    if quantize:
        cmd.append("--quantize")
    cmd.append(prompt)
    env = {**os.environ, "QUERN_LOG_FORMAT": "json"}
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT after {timeout}s: {model_dir.name} threads={threads} quantize={quantize}", file=sys.stderr)
        return None
    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode}): {model_dir.name} threads={threads} quantize={quantize}\n{result.stderr[-500:]}", file=sys.stderr)
        return None
    # The line we want is the last "generation complete" log entry; scan
    # from the end since stderr also carries earlier lines (thread count,
    # hardware, model-loaded) we don't need here.
    for line in reversed(result.stderr.splitlines()):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        fields = entry.get("fields", {})
        if fields.get("message") == "generation complete":
            return fields
    print(f"  no 'generation complete' line found for {model_dir.name} threads={threads} quantize={quantize}", file=sys.stderr)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", default="target/release/quern", help="path to the quern binary (default: %(default)s)")
    parser.add_argument("--models-dir", default="models", help="root folder of downloaded models (default: %(default)s)")
    parser.add_argument("--models", nargs="*", default=None, help="only these model folder names, default: every model under --models-dir")
    parser.add_argument("--threads", nargs="*", type=int, default=[1, 2, 4, os.cpu_count() or 4], help="thread counts to try (default: %(default)s)")
    parser.add_argument("--quantize", choices=["both", "on", "off"], default="both", help="whether to also benchmark with --quantize (default: %(default)s)")
    parser.add_argument("--max", type=int, default=64, help="tokens to decode per run (default: %(default)s)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt used for every run (fixed, for comparable prefill length)")
    parser.add_argument("--seed", type=int, default=1, help="seed, fixed across runs for comparable output (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=180.0, help="per-run timeout in seconds (default: %(default)s)")
    parser.add_argument("--csv", default=None, help="also append results to this CSV file")
    args = parser.parse_args()

    if not Path(args.binary).is_file():
        sys.exit(f"binary not found: {args.binary} (run `cargo build --release` first)")

    models = discover_models(Path(args.models_dir), args.models)
    if not models:
        sys.exit(f"no model found under {args.models_dir} (with --models: {args.models})")

    quantize_settings = {"both": [False, True], "on": [True], "off": [False]}[args.quantize]
    # De-duplicate while keeping the order the user asked for, in case
    # --threads repeats a value.
    thread_counts = list(dict.fromkeys(args.threads))

    rows = []
    header = f"{'model':<20} {'threads':>7} {'quantize':>8} {'prefill tok/s':>14} {'decode tok/s':>13}"
    print(header)
    print("-" * len(header))
    for model_dir in models:
        for threads in thread_counts:
            for quantize in quantize_settings:
                fields = run_once(args.binary, model_dir, threads, quantize, args.max, args.prompt, args.seed, args.timeout)
                if fields is None:
                    continue
                prefill = fields.get("prefill_tokens_per_sec", float("nan"))
                decode = fields.get("decode_tokens_per_sec", float("nan"))
                print(f"{model_dir.name:<20} {threads:>7} {str(quantize):>8} {prefill:>14.2f} {decode:>13.2f}")
                rows.append({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model_dir.name, "threads": threads, "quantize": quantize, "prefill_tokens_per_sec": prefill, "decode_tokens_per_sec": decode})

    if args.csv and rows:
        csv_path = Path(args.csv)
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
        print(f"\nappended {len(rows)} row(s) to {csv_path}")


if __name__ == "__main__":
    main()
