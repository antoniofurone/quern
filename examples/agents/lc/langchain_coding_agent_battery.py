# Coding-agent test battery (issues #141 and #140) via LangChain, against
# a model this project already supports (default: Qwen3-30B-A3B) instead
# of building a new architecture (#134) just to find out whether one is
# needed. Seven scenarios no example/test in this project had scripted
# before (file read+edit, a multi-tool call where the second call's
# argument depends on the first's result, a tool call that fails, a fact
# buried mid-document rather than near the end, whether the model stops
# once it actually has the answer, two *independent* tool calls that
# could be issued in one turn, and a longer "read two files then write a
# third" task) -- see ../agent_battery_scenarios.py for the tasks and
# their mechanical, non-LLM-judged correctness checks, shared unmodified
# with this script's ADK counterpart so both frameworks are graded on
# exactly the same tasks.
#
# LangChain has no automatic tool-execution loop in this project's
# examples (see README.md's "What works today" for why) -- this script
# drives one itself, bounded to MAX_ITERATIONS rounds per scenario, same
# caution as lc/langchain_tool_loop.py's bounded single hop: a small or
# confused model could otherwise call tools forever and strand a billed
# VM running.
#
#   quern serve --model-dir models/Qwen3-30B-A3B --port 8100 --gpu --quantize
#   python langchain_coding_agent_battery.py
#   python langchain_coding_agent_battery.py --model Qwen2.5-0.5B-Instruct --out /tmp/battery.json
#
# Pass --quern-log <path> if quern serve's own stderr was captured with
# QUERN_LOG_FORMAT=json (e.g. `QUERN_LOG_FORMAT=json quern serve ... 2>server.log`):
# every "generation complete" line in it is matched back, in order, to
# the request that produced it -- one real HTTP request per loop
# iteration here, so order is exact, same technique as
# scripts/qualify.py (issue #130). Omit it to get only this script's own
# client-side wall-clock timing.

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_battery_scenarios import SCENARIOS, TOOLS, reset_repo  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from qualify import parse_server_metrics  # noqa: E402

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

MAX_ITERATIONS = 8
TOOLS_BY_NAME = {fn.__name__: fn for fn in TOOLS}


def run_scenario(llm, prompt: str) -> dict:
    messages = [HumanMessage(prompt)]
    calls: list[tuple[str, dict]] = []
    call_rounds: list[int] = []  # len(resp.tool_calls) for the round each call in `calls` came from (issue #140)
    requests = 0
    started = time.monotonic()
    final_text = None
    for _ in range(MAX_ITERATIONS):
        resp = llm.invoke(messages)
        requests += 1
        if not resp.tool_calls:
            final_text = resp.content
            break
        messages.append(resp)
        round_size = len(resp.tool_calls)
        for call in resp.tool_calls:
            fn = TOOLS_BY_NAME.get(call["name"])
            try:
                result = fn(**call["args"]) if fn else f"error: unknown tool {call['name']!r}"
            except Exception as e:  # a malformed-args tool call is itself part of what this battery measures
                result = f"error: {e}"
            calls.append((call["name"], call["args"]))
            call_rounds.append(round_size)
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    else:
        final_text = f"(gave up after {MAX_ITERATIONS} tool-call rounds without a final answer)"
    elapsed = round(time.monotonic() - started, 2)
    parallel_calls_observed = any(n >= 2 for n in call_rounds)
    return {"final_text": final_text, "calls": calls, "call_rounds": call_rounds, "parallel_calls_observed": parallel_calls_observed, "requests": requests, "elapsed_s": elapsed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--model", default="Qwen3-30B-A3B")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--no-think", action="store_true", default=True, help="enable_thinking=false (default: on -- Qwen3 reasons by default, see README.md)")
    parser.add_argument("--think", dest="no_think", action="store_false", help="leave enable_thinking at the model's own default")
    parser.add_argument("--quern-log", default=None, help="path quern serve's own QUERN_LOG_FORMAT=json stderr was captured to (issue #130); omit for client-side timing only")
    parser.add_argument("--out", default=None, help="where to save the full JSON report (default: stdout only)")
    args = parser.parse_args()

    extra_body = {"enable_thinking": False} if args.no_think else {}
    llm = ChatOpenAI(base_url=args.base_url, api_key="not-needed", model=args.model, temperature=0.1, max_tokens=args.max_tokens, seed=2, extra_body=extra_body).bind_tools(TOOLS)

    results = []
    for scenario in SCENARIOS:
        reset_repo()
        print(f"running: {scenario['name']} ...", end=" ", flush=True)
        r = run_scenario(llm, scenario["prompt"])
        verdict = scenario["score"](r["final_text"] or "", r["calls"])
        r.update(verdict)
        r["name"] = scenario["name"]
        results.append(r)
        parallel_note = " [parallel tool calls observed]" if r["parallel_calls_observed"] else ""
        print(f"{'PASS' if verdict['correct'] else 'FAIL'} ({r['elapsed_s']}s, {r['requests']} requests) -- {verdict['reason']}{parallel_note}")

    if args.quern_log:
        server_metrics = iter(parse_server_metrics(Path(args.quern_log)))
        for r in results:
            r["server_metrics"] = [next(server_metrics, None) for _ in range(r["requests"])]

    report = {"framework": "langchain", "model": args.model, "base_url": args.base_url, "no_think": args.no_think, "results": results, "passed": sum(r["correct"] for r in results), "total": len(results)}
    print(f"\n{report['passed']}/{report['total']} scenarios passed")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"saved full report to {args.out}")


if __name__ == "__main__":
    main()
