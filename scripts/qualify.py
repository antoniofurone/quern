#!/usr/bin/env python3
"""Scripted correctness/behavior qualification battery for `quern serve`
(issue #66). Distinct from `scripts/bench.py` (issue #42): that one
measures throughput only. This one runs a fixed set of prompts -- the
same ones used manually, by hand, across `docs/models/` to compare
Qwen3-0.6B and Llama-3.2-1B (JSON extraction, PII substitution, a
multi-item JSON array, a logic riddle, a multi-type PII listing) plus a
full tool-call round trip (issue #60's multi-turn support) -- against a
model, and saves every raw response to a report file for a human to
read afterward. It does not grade answers right or wrong: these are
open-ended generations, same as every manual comparison so far.

Exists so that once testing moves to rented/company cloud hardware
(issue #61's GPU work, issue #65's MoE models), a session is: boot the
VM, run this once against `--model-dir`, collect the report, tear the
VM down -- not the one-off manual `curl`/CLI runs used until now, which
waste billed time deciding the next command.

Uses only the standard library (urllib): no dependency to install,
consistent with `fetch_hf_model.py`/`bench.py`. Starts its own
`quern serve` subprocess (so a bare model directory is all that's
needed) and always stops it again on exit, even on error -- a stuck
generation gets its own per-request timeout instead of stranding the
server (and a billed VM) running forever, the same failure mode already
seen once with an unbounded agent-executor tool loop (see the project's
own `examples/agents/README.md`).

The server's own stderr (`QUERN_LOG_FORMAT=json`, forced regardless of
the calling environment) is redirected to a log file next to `--out`
(or `--log`), not discarded -- issue #130. Every request this script
sends is handled strictly one at a time (no concurrency), so each
request's own `"generation complete"` line (real `prefill_tokens_per_sec`
and `decode_tokens_per_sec`, computed server-side) is matched back to it
by order, not by timestamp: `generate::complete` logs exactly one such
line per request, in the order it handled them.

Usage:
    python3 scripts/qualify.py --model-dir models/Qwen3-0.6B
    python3 scripts/qualify.py --model-dir models/Llama-3.2-1B-Instruct --no-think --out /tmp/llama.json
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Byte-identical to the five prompts in docs/models/qwen3.md's "Manual
# verification" section (also reused, unchanged, in docs/models/llama.md)
# -- same text, same seed/temperature/frequency_penalty/max_tokens per
# prompt, now sent through `quern serve`'s chat endpoint (a real
# chat_template render) instead of raw-completion `quern --seed ...`.
PROMPTS = [
    {
        "name": "json_extraction",
        "user": 'Extract the name, email and amount from the text below and output them as JSON with keys "name", "email", "amount".\n\nText: Invoice sent to Jane Doe (jane.doe@example.com) for a total of $420.50.\n\nJSON:',
        "max_tokens": 80, "seed": 5, "temperature": 0.1, "frequency_penalty": 0.3,
    },
    {
        "name": "pii_substitution",
        "user": "Replace the email address in the sentence below with [EMAIL]. Output only the resulting sentence.\n\nSentence: Contact Jane Doe at jane.doe@example.com for details.\n\nResult:",
        "max_tokens": 220, "seed": 2, "temperature": 0.1, "frequency_penalty": 0.3,
    },
    {
        "name": "json_array_extraction",
        "user": 'Extract every line item from the order below into a JSON array. Each element must have keys "item", "qty" and "price_usd" (a number).\n\nOrder:\n2x Wireless Mouse @ $19.99 each\n1x USB-C Hub @ $34.50\n3x Notebook @ $4.25 each\n\nJSON:',
        "max_tokens": 250, "seed": 7, "temperature": 0.1, "frequency_penalty": 0.3,
    },
    {
        "name": "logic_riddle",
        "user": "Answer the riddle with a single word, then stop.\n\nThree friends, Alice, Bob and Carol, each have a different pet: a cat, a dog, and a fish. Alice does not have the fish. Bob does not have the cat or the fish. What pet does Bob have?\n\nAnswer:",
        "max_tokens": 180, "seed": 11, "temperature": 0.1, "frequency_penalty": 0.3,
    },
    {
        "name": "multi_type_pii_listing",
        "user": 'Read the text, then list every piece of personal data found, one per line, as "TYPE: VALUE".\n\nText: Please send the contract to Dr. Elena Varga at elena.varga@medclinic.it or call her at +39 06 1234567. Her patient file number is PT-88213.\n\nList:',
        "max_tokens": 180, "seed": 4, "temperature": 0.1, "frequency_penalty": 0.3,
    },
]

# Same tool and prompt as examples/agents/langchain_tool_loop.py, reimplemented
# over raw HTTP here instead of via LangChain, to keep this script
# dependency-free.
TOOL_DEF = {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
TOOL_USER_PROMPT = "What is the weather in Paris?"


def post_json(url: str, body: dict, timeout: float) -> tuple[int | None, dict | None, str | None]:
    """POSTs `body` as JSON to `url`. Returns (status, parsed_body, error) --
    exactly one of parsed_body/error is set. A timeout or connection error
    is reported the same way as an HTTP error status, not raised: one bad
    prompt should not abort the rest of the battery."""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), None
    except socket.timeout:
        return None, None, f"timed out after {timeout}s"
    except urllib.error.HTTPError as e:
        # An HTTP error status is always an error, never a parsed_body --
        # the docstring's own "exactly one of parsed_body/error is set"
        # contract. The previous version violated it: this server's error
        # responses are themselves valid JSON (`{"error": {"message":
        # ..., "type": ...}}`), so `json.loads` here succeeded and the
        # real message silently became an unused `parsed_body` instead of
        # `error` -- every caller then saw `error=None`, `content=None`,
        # with no way to tell a real failure from an empty response (hit
        # investigating issue #134's RunPod qualification run, where
        # every request failed render with a message buried exactly here).
        raw = e.read()
        try:
            body_json = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return e.code, None, f"HTTP {e.code}, non-JSON body"
        error_obj = body_json.get("error") if isinstance(body_json, dict) else None
        message = error_obj.get("message") if isinstance(error_obj, dict) else None
        return e.code, None, message or f"HTTP {e.code}: {body_json}"
    except urllib.error.URLError as e:
        return None, None, str(e.reason)


def read_log_tail(log_path: Path, n_bytes: int = 2000) -> str:
    """Reads the last `n_bytes` of the server's log file, via its own
    read-only handle -- independent of the write handle `main` passed to
    `subprocess.Popen` as `stderr`, so it's safe to call while the server
    is still writing (startup-failure diagnostics) or after it exited."""
    try:
        return log_path.read_bytes()[-n_bytes:].decode("utf-8", errors="replace")
    except OSError:
        return ""


def parse_server_metrics(log_path: Path) -> list[dict]:
    """Parses every `"generation complete"` line out of the server's
    `QUERN_LOG_FORMAT=json` log, in file order -- the per-request
    `prefill_tokens_per_sec`/`decode_tokens_per_sec` `quern serve` already
    computes and logs, matched back to the request that produced it by
    this script's own caller (issue #130; see module docstring for why
    order, not timestamp, is the right match key here)."""
    metrics = []
    try:
        lines = log_path.read_text().splitlines()
    except OSError:
        return metrics
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        fields = entry.get("fields", {})
        if fields.get("message") == "generation complete":
            metrics.append({k: v for k, v in fields.items() if k != "message"})
    return metrics


def wait_for_health(base_url: str, startup_timeout: float) -> bool:
    # /health is GET, not POST -- a tiny direct check instead of reusing post_json.
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, socket.timeout):
            pass
        time.sleep(0.5)
    return False


def run_correctness_prompt(base_url: str, prompt: dict, no_think: bool, timeout: float) -> dict:
    body = {
        "messages": [{"role": "user", "content": prompt["user"]}],
        "max_tokens": prompt["max_tokens"],
        "temperature": prompt["temperature"],
        "frequency_penalty": prompt["frequency_penalty"],
        "seed": prompt["seed"],
    }
    if no_think:
        body["enable_thinking"] = False
    started = time.monotonic()
    status, parsed, error = post_json(f"{base_url}/v1/chat/completions", body, timeout)
    elapsed = round(time.monotonic() - started, 2)
    result = {"name": prompt["name"], "elapsed_s": elapsed, "http_status": status, "error": error}
    if parsed is not None:
        choice = (parsed.get("choices") or [{}])[0]
        message = choice.get("message", {})
        result["content"] = message.get("content")
        result["finish_reason"] = choice.get("finish_reason")
        result["usage"] = parsed.get("usage")
    return result


def run_tool_round_trip(base_url: str, no_think: bool, timeout: float) -> dict:
    body: dict = {
        "messages": [{"role": "user", "content": TOOL_USER_PROMPT}],
        "max_tokens": 60,
        "temperature": 0.1,
        "seed": 2,
        "tools": [TOOL_DEF],
    }
    if no_think:
        body["enable_thinking"] = False
    started = time.monotonic()
    status, parsed, error = post_json(f"{base_url}/v1/chat/completions", body, timeout)
    first_leg = {"http_status": status, "error": error}
    if parsed is None:
        return {"name": "tool_call_round_trip", "elapsed_s": round(time.monotonic() - started, 2), "first_leg": first_leg, "second_leg": None}

    message = (parsed.get("choices") or [{}])[0].get("message", {})
    tool_calls = message.get("tool_calls") or []
    first_leg["tool_calls"] = tool_calls
    first_leg["finish_reason"] = (parsed.get("choices") or [{}])[0].get("finish_reason")

    second_leg = None
    if tool_calls:
        # A fixed stub result, same as examples/agents/langchain_tool_loop.py's
        # get_weather -- the point here is exercising the round trip
        # mechanics (issue #60), not a real weather lookup.
        assistant_turn = {"role": "assistant", "content": None, "tool_calls": tool_calls}
        tool_turn = {"role": "tool", "content": "sunny, 18C"}
        body2 = dict(body)
        body2["messages"] = body["messages"] + [assistant_turn, tool_turn]
        del body2["tools"]
        status2, parsed2, error2 = post_json(f"{base_url}/v1/chat/completions", body2, timeout)
        second_leg = {"http_status": status2, "error": error2}
        if parsed2 is not None:
            msg2 = (parsed2.get("choices") or [{}])[0].get("message", {})
            second_leg["content"] = msg2.get("content")
            second_leg["finish_reason"] = (parsed2.get("choices") or [{}])[0].get("finish_reason")

    return {"name": "tool_call_round_trip", "elapsed_s": round(time.monotonic() - started, 2), "first_leg": first_leg, "second_leg": second_leg}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", default="target/release/quern", help="path to the quern binary (default: %(default)s)")
    parser.add_argument("--model-dir", required=True, help="model directory to qualify, passed straight to `quern serve`")
    parser.add_argument("--port", type=int, default=8099, help="port for the `quern serve` instance this script starts (default: %(default)s)")
    parser.add_argument("--threads", type=int, default=None, help="passed through to `quern serve --threads`, default: let quern pick")
    parser.add_argument("--max-ram-pct", type=int, default=None, help="passed through to `quern serve --max-ram-pct`, default: let quern pick (its own default, 50)")
    parser.add_argument("--quantize", action="store_true", help="passed through to `quern serve --quantize`")
    parser.add_argument("--gpu", action="store_true", help="passed through to `quern serve --gpu` (issue #77; Qwen3 only, requires a binary built with --features gpu and a real CUDA device, otherwise quern itself falls back to the CPU and logs why)")
    parser.add_argument("--no-think", action="store_true", help="passed as enable_thinking=false on every request (Qwen3-style reasoning models only)")
    parser.add_argument("--timeout", type=float, default=180.0, help="per-request timeout in seconds (default: %(default)s)")
    parser.add_argument("--startup-timeout", type=float, default=120.0, help="seconds to wait for the server to report healthy before giving up (default: %(default)s)")
    parser.add_argument("--out", default=None, help="where to save the full JSON report (default: qualify_<model>_<timestamp>.json in the current directory)")
    parser.add_argument("--log", default=None, help="where to save quern serve's own stderr log (default: --out's path with a .log extension)")
    args = parser.parse_args()

    if not Path(args.binary).is_file():
        sys.exit(f"binary not found: {args.binary} (run `cargo build --release` first)")
    if not Path(args.model_dir).is_dir():
        sys.exit(f"model directory not found: {args.model_dir}")

    model_name = Path(args.model_dir.rstrip("/")).name
    out_path = Path(args.out) if args.out else Path(f"qualify_{model_name}_{time.strftime('%Y%m%dT%H%M%S')}.json")
    log_path = Path(args.log) if args.log else out_path.with_suffix(".log")

    cmd = [args.binary, "serve", "--model-dir", args.model_dir, "--port", str(args.port)]
    if args.threads:
        cmd += ["--threads", str(args.threads)]
    if args.max_ram_pct:
        cmd += ["--max-ram-pct", str(args.max_ram_pct)]
    if args.quantize:
        cmd.append("--quantize")
    if args.gpu:
        cmd.append("--gpu")

    # Forced to "json" regardless of the calling environment: this script
    # parses the log itself (parse_server_metrics), which needs the
    # structured form, not whatever the caller's shell happened to export.
    env = {**os.environ, "QUERN_LOG_FORMAT": "json"}

    print(f"starting: {' '.join(cmd)} (log: {log_path})")
    with open(log_path, "w") as log_file:
        server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log_file, env=env)
        base_url = f"http://127.0.0.1:{args.port}"
        try:
            if not wait_for_health(base_url, args.startup_timeout):
                stderr_tail = read_log_tail(log_path) if server.poll() is not None else ""
                sys.exit(f"server never became healthy within {args.startup_timeout}s (exited: {server.poll() is not None}){chr(10)}{stderr_tail}")

            results = []
            for prompt in PROMPTS:
                print(f"running: {prompt['name']} ...", end=" ", flush=True)
                r = run_correctness_prompt(base_url, prompt, args.no_think, args.timeout)
                results.append(r)
                print(f"{r.get('finish_reason', r.get('error'))} ({r['elapsed_s']}s)")

            print("running: tool_call_round_trip ...", end=" ", flush=True)
            tool_result = run_tool_round_trip(base_url, args.no_think, args.timeout)
            results.append(tool_result)
            print(f"{tool_result['second_leg'].get('finish_reason') if tool_result['second_leg'] else 'no tool call detected'} ({tool_result['elapsed_s']}s)")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()

    # The server has fully exited and its log file is closed/flushed now --
    # safe to match its "generation complete" lines back to the requests
    # that produced them, in the order both happened (issue #130).
    server_metrics = iter(parse_server_metrics(log_path))
    for r in results:
        if r is tool_result:
            continue
        r["server_metrics"] = next(server_metrics, None)
    tool_result["first_leg"]["server_metrics"] = next(server_metrics, None)
    if tool_result.get("second_leg") is not None:
        tool_result["second_leg"]["server_metrics"] = next(server_metrics, None)

    report = {
        "model_dir": args.model_dir, "model_name": model_name, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "no_think": args.no_think, "gpu": args.gpu, "log_path": str(log_path), "results": results,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nsaved full report to {out_path}")


if __name__ == "__main__":
    main()
