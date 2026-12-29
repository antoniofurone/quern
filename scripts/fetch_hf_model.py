#!/usr/bin/env python3
"""Downloads from Hugging Face the files `quern` needs for a model and
saves them to a local folder, ready for `quern --model-dir DIR "prompt"`.

Uses only the standard library (urllib): no dependency to install.

Works for any repo publishing weights as `model.safetensors` (optionally
sharded, with a `model.safetensors.index.json`) for a supported
architecture: GPT-2-family (needs `vocab.json` + `merges.txt`) or Gemma
(needs `tokenizer.json`). Every file below is tried; a 404 for one that
doesn't apply to this repo's family (e.g. `merges.txt` for a Gemma repo)
is not an error, it's just skipped. If the repo only publishes
"pytorch_model.bin" (no "model.safetensors"), this script isn't enough: it
would need a separate converter, which quern doesn't provide.

Gated repos (e.g. `google/gemma-2b`: requires accepting Google's license
on huggingface.co first) need an access token. Reads one, if present, from
`--token-file` (default `~/.cache/huggingface/token`, the same path
`huggingface-cli login` writes) or the `HF_TOKEN` environment variable.
Never pass a token on the command line (`--token`): it would end up in
shell history and `ps` output; a file or env var doesn't.

Usage:
    python3 scripts/fetch_hf_model.py --repo distilgpt2 --out models/distilgpt2
    python3 scripts/fetch_hf_model.py --repo google/gemma-2b --out models/gemma-2b
"""
import argparse
import http.client
import json
import os
import time
import urllib.error
import urllib.request

# HTTP status codes worth retrying (transient server-side trouble), as
# opposed to 404 (this repo's family genuinely doesn't have this file)
# or 401/403 (a real access problem no retry would fix) -- both handled
# separately in `fetch` below.
RETRYABLE_HTTP_CODES = (500, 502, 503, 504)

# Network-level exceptions worth retrying: a connection that dropped or
# timed out partway through a transfer, not a problem with the request
# itself. `urllib.error.URLError` also covers `HTTPError` (its own
# subclass) -- `fetch` always catches `HTTPError` first, so by the time
# this tuple's `URLError` branch runs, it's already a non-HTTP failure
# (DNS, TCP reset, etc).
RETRYABLE_NETWORK_ERRORS = (TimeoutError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError, http.client.IncompleteRead, urllib.error.URLError)

# Every file that some supported family might need. Tried in this order;
# a 404 just means "this repo's family doesn't use this file".
# `tokenizer_config.json` carries `chat_template` (issue #54): present on
# instruct/chat-tuned repos, absent on base ones -- a 404 for the latter is
# expected, not an error, same as every other optional file here.
# `chat_template.jinja` (issue #134): some repos -- gpt-oss's included,
# confirmed real -- ship the chat template as its own sibling file instead
# of inlining it into `tokenizer_config.json`'s own field; `ChatTemplate::
# load` (src/serve/chat.rs) falls back to reading it when the inline field
# is absent, so it needs to actually be on disk for that fallback to find.
CANDIDATE_FILES = [
    "config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors",
    "model.safetensors.index.json",
]


def read_token(token_file: str) -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token.strip()
    expanded = os.path.expanduser(token_file)
    if os.path.isfile(expanded):
        with open(expanded) as f:
            return f.read().strip()
    return None


def remote_size(url: str, token: str | None) -> int | None:
    """The file's size per a HEAD request, or `None` on any failure
    (404, a repo/CDN that doesn't support HEAD cleanly, a network
    hiccup) -- deliberately not distinguishing *why*, since every
    failure case here has the same safe fallback: `fetch` just downloads
    normally, exactly as if this check didn't exist."""
    req = urllib.request.Request(url, method="HEAD")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            length = resp.headers.get("Content-Length")
            return int(length) if length is not None else None
    except Exception:
        return None


def fetch(repo: str, filename: str, out_dir: str, token: str | None, max_retries: int = 5) -> bool:
    """Downloads `filename` to `out_dir`. Returns False (and leaves no
    file behind) if the repo doesn't have it (404) -- that's expected for
    the files outside this repo's own family, not an error.

    Skips the download entirely if `dest` already exists with exactly the
    byte size the server reports (a cheap HEAD request) -- so re-running
    this script after a crash partway through a large, many-shard model
    doesn't re-fetch every shard already complete on disk, only the one
    that was interrupted (and whatever came after it). Retries up to
    `max_retries` times, with exponential backoff, on a transient
    connection/read failure or a 5xx server error (issue #134: a 38GB,
    9-shard download died on shard 6/9 from a single read timeout, with
    no retry and -- before the skip-if-complete check above existed --
    no way to resume without re-fetching shards 1-5 too). Each retry
    restarts *this* file's download from scratch, not a byte-range
    resume: HF's CDN redirects make that meaningfully harder to get
    right, and this function's own worst case for one retry (one
    safetensors shard) is a few GB, not the whole model."""
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    dest = os.path.join(out_dir, filename)

    expected_size = remote_size(url, token)
    if expected_size is not None and os.path.isfile(dest) and os.path.getsize(dest) == expected_size:
        print(f"gia' presente, salto: {dest} ({expected_size} byte)")
        return True

    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")

    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                print(f"scarico {url} -> {dest}" + (f" (tentativo {attempt}/{max_retries})" if attempt > 1 else ""))
                with open(dest, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if e.code in (401, 403):
                raise SystemExit(
                    f"{url}: accesso negato (HTTP {e.code}). Se e' un repo con licenza da accettare "
                    "(es. google/gemma-2b), accettala su huggingface.co, genera un token di lettura su "
                    "huggingface.co/settings/tokens, e passalo con --token-file o la variabile HF_TOKEN."
                )
            if e.code not in RETRYABLE_HTTP_CODES or attempt == max_retries:
                raise
            last_err = e
        except RETRYABLE_NETWORK_ERRORS as e:
            if attempt == max_retries:
                raise
            last_err = e
        wait = 2**attempt
        print(f"{url}: errore transitorio ({last_err!r}), nuovo tentativo tra {wait}s ({attempt}/{max_retries})")
        time.sleep(wait)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="repo Hugging Face, es. distilgpt2 o google/gemma-2b")
    ap.add_argument("--out", required=True, help="cartella locale di destinazione")
    ap.add_argument("--token-file", default="~/.cache/huggingface/token", help="percorso del token HF (default: ~/.cache/huggingface/token)")
    args = ap.parse_args()

    token = read_token(args.token_file)
    os.makedirs(args.out, exist_ok=True)

    fetched = {f: fetch(args.repo, f, args.out, token) for f in CANDIDATE_FILES}

    # Sharded safetensors (e.g. Gemma): the index lists every shard
    # filename under "weight_map"; fetch each one too.
    if fetched["model.safetensors.index.json"]:
        with open(os.path.join(args.out, "model.safetensors.index.json")) as f:
            index = json.load(f)
        shard_names = sorted(set(index["weight_map"].values()))
        for shard in shard_names:
            fetch(args.repo, shard, args.out, token)
    elif not fetched["model.safetensors"]:
        raise SystemExit(f"{args.repo}: ne' model.safetensors ne' model.safetensors.index.json trovati -- repo non supportato (forse solo pytorch_model.bin?)")

    print(f"fatto: modello pronto in {args.out}")


if __name__ == "__main__":
    main()
