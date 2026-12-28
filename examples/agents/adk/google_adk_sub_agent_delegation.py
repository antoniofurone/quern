# Sub-agent delegation (issue #140's third remaining gap -- see
# ../lc/langchain_sub_agent_delegation.py's header for the full context
# and why Qwen3-30B-A3B, not #134's not-yet-built gpt-oss-20b, is the
# model this is checked against first) via Google ADK's own **native**
# multi-agent support, unlike the LangChain script's hand-rolled
# delegate_to_specialist tool.
#
# ADK's LlmAgent accepts a `mode` field (confirmed in the installed
# google-adk==2.17.1: `Literal['chat', 'task', 'single_turn']`). A
# sub-agent with mode="single_turn", attached to a parent via
# `sub_agents=[...]`, is automatically wrapped as a tool the parent's
# model can call (`_SingleTurnAgentTool`, built from `LlmAgent`'s own
# `_build_mode_tools` -- confirmed by reading
# google/adk/agents/llm_agent.py in the installed package) -- the parent
# never sees the sub-agent's own tool calls or reasoning, only its final
# answer, exactly the delegation shape #140 asks for. This is the
# idiomatic path in this ADK version: `AgentTool`'s own docstring says
# "Direct usage of AgentTool is discouraged" in favor of
# mode="single_turn" + sub_agents for exactly this case.
#
# The root agent has no tool of its own that can do arithmetic -- only
# the specialist sub-agent has `compute` -- so, same as the LangChain
# script, a correct final answer is only reachable by real delegation.
#
#   quern serve --model-dir models/Qwen3-30B-A3B --port 8100 --gpu --quantize
#   GOOGLE_API_KEY=unused python google_adk_sub_agent_delegation.py
#   GOOGLE_API_KEY=unused python google_adk_sub_agent_delegation.py --model Qwen2.5-0.5B-Instruct

import argparse
import ast
import asyncio
import operator

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

SCENARIO_TIMEOUT_S = 180.0
TASK = "What is 48219 divided by 3? Delegate the actual calculation to your specialist sub-agent, then tell me the result."
EXPECTED_ANSWER = "16073"  # 48219 / 3 exactly -- chosen so this isn't a lucky LLM mental-math guess

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.USub: operator.neg}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression node: {ast.dump(node)}")


def compute(expression: str) -> str:
    """Evaluate a simple arithmetic expression (+, -, *, /) and return the numeric result, e.g. "48219 / 3"."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"error: {e}"


async def main_async(args) -> None:
    extra_body = {"enable_thinking": False} if args.no_think else {}
    specialist_model = LiteLlm(model=f"openai/{args.model}", api_base=args.base_url, api_key="not-needed", temperature=0.1, max_tokens=args.max_tokens, seed=3, extra_body=extra_body)
    root_model = LiteLlm(model=f"openai/{args.model}", api_base=args.base_url, api_key="not-needed", temperature=0.1, max_tokens=args.max_tokens, seed=2, extra_body=extra_body)

    specialist = LlmAgent(
        name="calculation_specialist",
        description="Delegate here for any arithmetic calculation; give it the calculation to perform in plain language.",
        model=specialist_model,
        instruction="You are a calculation specialist. Use the compute tool to get exact numeric answers. Reply with just the result.",
        tools=[compute],
        mode="single_turn",
    )
    root = LlmAgent(
        name="quern_delegation_root",
        model=root_model,
        instruction="You are terse. You cannot do arithmetic yourself -- delegate any calculation to calculation_specialist.",
        sub_agents=[specialist],
    )

    runner = InMemoryRunner(agent=root, app_name="quern-sub-agent-delegation")
    session = await runner.session_service.create_session(app_name="quern-sub-agent-delegation", user_id="local-user")
    message = types.Content(role="user", parts=[types.Part(text=TASK)])

    texts: list[str] = []
    delegated = False
    timed_out = False

    async def drive():
        nonlocal delegated
        async for event in runner.run_async(user_id="local-user", session_id=session.id, new_message=message):
            for call in event.get_function_calls():
                if call.name == "calculation_specialist":
                    delegated = True
            # event.author distinguishes root.name from the sub-agent's own
            # name -- without this filter the sub-agent's own answer text
            # and the root's (often identical) final text both land in the
            # stream, so the printed "final answer" would show the number
            # twice (confirmed: happened on a real run before this filter
            # was added). Keep only what the root itself actually said.
            if event.content and event.content.parts and event.author == root.name:
                for part in event.content.parts:
                    if part.text:
                        texts.append(part.text)

    try:
        await asyncio.wait_for(drive(), timeout=SCENARIO_TIMEOUT_S)
    except asyncio.TimeoutError:
        timed_out = True

    final_text = f"(timed out after {SCENARIO_TIMEOUT_S}s)" if timed_out else "\n".join(texts)
    correct = delegated and EXPECTED_ANSWER in final_text
    print(f"delegated to calculation_specialist: {delegated}")
    print(f"root's final answer: {final_text}")
    print("PASS" if correct else "FAIL", f"-- expected {EXPECTED_ANSWER!r} in the final answer, reached only via real delegation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--model", default="Qwen3-30B-A3B")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--no-think", action="store_true", default=True, help="enable_thinking=false (default: on -- Qwen3 reasons by default, see README.md)")
    parser.add_argument("--think", dest="no_think", action="store_false", help="leave enable_thinking at the model's own default")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
