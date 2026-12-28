# Coding-agent test battery (issues #141 and #140) via Google ADK,
# against a model this project already supports (default: Qwen3-30B-A3B)
# instead of building a new architecture (#134) just to find out whether
# one is needed. Same seven scenarios as
# lc/langchain_coding_agent_battery.py, defined once in
# ../agent_battery_scenarios.py and shared unmodified so both frameworks
# are graded on exactly the same tasks.
#
# Unlike the LangChain script, this one does not drive the tool loop
# itself -- ADK's own `InMemoryRunner` already loops tool calls
# automatically (see README.md's "A real limitation found while testing
# the full loop" for the one confirmed failure mode of that: a small or
# confused model can loop forever). Each scenario therefore runs under a
# wall-clock `asyncio.wait_for` timeout rather than a bounded iteration
# count, and a timeout is recorded as a failed scenario, not a crash.
#
# Which tool was actually called, and with what arguments, isn't exposed
# directly by InMemoryRunner's event stream in a form this script wants
# to rely on -- so the three shared tools are each wrapped here to record
# every real call into `call_log` as a side effect, with the wrapped
# function's name/docstring/signature preserved (`functools.wraps`, which
# ADK's own schema introspection follows via `__wrapped__`) so the model
# sees exactly the same tool shape as the unwrapped versions LangChain's
# script binds directly.
#
#   quern serve --model-dir models/Qwen3-30B-A3B --port 8100 --gpu --quantize
#   GOOGLE_API_KEY=unused python google_adk_coding_agent_battery.py
#   GOOGLE_API_KEY=unused python google_adk_coding_agent_battery.py --model Qwen2.5-0.5B-Instruct --out /tmp/battery.json
#
# No --quern-log/server-metrics option here, unlike the LangChain script:
# InMemoryRunner's internal loop makes one real HTTP request per
# iteration too, but this script has no reliable way to count exactly
# how many requests one `run_async` call issued (the event stream mixes
# text and function-call events without a documented 1:1 request
# boundary), so matching quern's own log lines back to a request by order
# -- exact for the LangChain script, where every request is this script's
# own explicit `llm.invoke()` call -- would be a guess here instead of a
# measurement. Client-side wall-clock timing only; a real per-request
# server-side figure for this framework still needs scripts/qualify.py's
# technique applied somewhere that controls the request loop directly.

import argparse
import asyncio
import functools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_battery_scenarios import SCENARIOS, TOOLS, reset_repo  # noqa: E402

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

SCENARIO_TIMEOUT_S = 180.0


# issue #140's parallel_tool_calls scenario wants to know whether the
# model issued more than one tool call in a single turn. Unlike the
# LangChain script, this one doesn't drive the request loop itself, but
# each `Event` ADK yields still exposes `get_function_calls()` -- the raw
# list of calls the model actually requested in that turn, before
# execution -- so round sizes are measured directly from the event
# stream, not inferred from `call_log`'s side effects.
def logging_tools(call_log: list[tuple[str, dict]]):
    wrapped = []
    for fn in TOOLS:
        @functools.wraps(fn)
        def wrapper(*, _fn=fn, **kwargs):
            result = _fn(**kwargs)
            call_log.append((_fn.__name__, kwargs))
            return result
        wrapped.append(wrapper)
    return wrapped


async def run_scenario(model: LiteLlm, prompt: str) -> dict:
    call_log: list[tuple[str, dict]] = []
    agent = LlmAgent(name="quern_coding_agent_battery", model=model, instruction="You are terse.", tools=logging_tools(call_log))
    runner = InMemoryRunner(agent=agent, app_name="quern-coding-agent-battery")
    session = await runner.session_service.create_session(app_name="quern-coding-agent-battery", user_id="local-user")
    message = types.Content(role="user", parts=[types.Part(text=prompt)])

    started = time.monotonic()
    texts = []
    call_rounds: list[int] = []
    timed_out = False
    try:
        async def drive():
            async for event in runner.run_async(user_id="local-user", session_id=session.id, new_message=message):
                function_calls = event.get_function_calls()
                if function_calls:
                    call_rounds.append(len(function_calls))
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if part.text:
                            texts.append(part.text)
        await asyncio.wait_for(drive(), timeout=SCENARIO_TIMEOUT_S)
    except asyncio.TimeoutError:
        timed_out = True
    elapsed = round(time.monotonic() - started, 2)
    final_text = ("(timed out after {}s without a final answer)".format(SCENARIO_TIMEOUT_S) if timed_out else "\n".join(texts))
    parallel_calls_observed = any(n >= 2 for n in call_rounds)
    return {"final_text": final_text, "calls": call_log, "call_rounds": call_rounds, "parallel_calls_observed": parallel_calls_observed, "elapsed_s": elapsed, "timed_out": timed_out}


async def main_async(args) -> dict:
    extra_body = {"enable_thinking": False} if args.no_think else {}
    model = LiteLlm(model=f"openai/{args.model}", api_base=args.base_url, api_key="not-needed", temperature=0.1, max_tokens=args.max_tokens, seed=2, extra_body=extra_body)

    results = []
    for scenario in SCENARIOS:
        reset_repo()
        print(f"running: {scenario['name']} ...", end=" ", flush=True)
        r = await run_scenario(model, scenario["prompt"])
        verdict = {"correct": False, "reason": f"timed out after {SCENARIO_TIMEOUT_S}s"} if r["timed_out"] else scenario["score"](r["final_text"], r["calls"])
        r.update(verdict)
        r["name"] = scenario["name"]
        results.append(r)
        parallel_note = " [parallel tool calls observed]" if r["parallel_calls_observed"] else ""
        print(f"{'PASS' if verdict['correct'] else 'FAIL'} ({r['elapsed_s']}s, {len(r['calls'])} tool calls) -- {verdict['reason']}{parallel_note}")

    return {"framework": "adk", "model": args.model, "base_url": args.base_url, "no_think": args.no_think, "results": results, "passed": sum(r["correct"] for r in results), "total": len(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--model", default="Qwen3-30B-A3B")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--no-think", action="store_true", default=True, help="enable_thinking=false (default: on -- Qwen3 reasons by default, see README.md)")
    parser.add_argument("--think", dest="no_think", action="store_false", help="leave enable_thinking at the model's own default")
    parser.add_argument("--out", default=None, help="where to save the full JSON report (default: stdout only)")
    args = parser.parse_args()

    report = asyncio.run(main_async(args))
    print(f"\n{report['passed']}/{report['total']} scenarios passed")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"saved full report to {args.out}")


if __name__ == "__main__":
    main()
