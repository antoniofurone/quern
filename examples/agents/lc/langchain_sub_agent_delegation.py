# Sub-agent delegation (issue #140's third remaining gap, after
# #141/#140 already covered file edit, dependent multi-tool calls, tool
# errors, long context, completion signal and parallel tool calls -- see
# ../agent_battery_scenarios.py) against a model this project already
# supports (default: Qwen3-30B-A3B), same "check an already-supported
# model before building #134's new architecture" reasoning as #141.
#
# LangChain has no built-in multi-agent primitive in this project's
# examples (no LangGraph dependency -- #140's own issue body explicitly
# leaves that choice to whoever picks it up: "Doesn't commit to... whether
# LangGraph gets added as a new dependency for the multi-agent case").
# This script deliberately doesn't add it: delegation is hand-rolled as
# one tool, `delegate_to_specialist`, whose implementation is itself a
# second, independent `ChatOpenAI` (the "specialist") with its own system
# prompt and its own tool (`compute`), run through a small bounded loop
# exactly like `langchain_coding_agent_battery.py`'s `run_scenario`. The
# root agent cannot compute anything itself -- it has no `compute` tool of
# its own -- so a correct final answer is only reachable by actually
# delegating, not by the root guessing.
#
# Compare with google_adk_sub_agent_delegation.py, which instead uses
# ADK's own native mode="single_turn" sub-agent delegation (no
# hand-rolled tool needed there) -- the two scripts intentionally differ
# in *how* delegation is wired, while delegating the exact same task, so
# the frameworks' native-vs-hand-rolled tradeoff for this capability is
# visible side by side.
#
#   quern serve --model-dir models/Qwen3-30B-A3B --port 8100 --gpu --quantize
#   python langchain_sub_agent_delegation.py
#   python langchain_sub_agent_delegation.py --model Qwen2.5-0.5B-Instruct

import argparse
import ast
import operator

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

MAX_ITERATIONS = 6
TASK = "What is 48219 divided by 3? Delegate the actual calculation to your specialist, then tell me the result."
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


@tool
def compute(expression: str) -> str:
    """Evaluate a simple arithmetic expression (+, -, *, /) and return the numeric result, e.g. "48219 / 3"."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"error: {e}"


def run_specialist(specialist_llm, task: str) -> str:
    """The specialist's own bounded tool loop -- same shape as the coding-agent battery's run_scenario,
    just scoped to one tool (compute) and one task handed down from the root agent."""
    messages = [HumanMessage(task)]
    for _ in range(MAX_ITERATIONS):
        resp = specialist_llm.invoke(messages)
        if not resp.tool_calls:
            return resp.content
        messages.append(resp)
        for call in resp.tool_calls:
            result = compute.invoke(call["args"]) if call["name"] == "compute" else f"error: unknown tool {call['name']!r}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return f"(specialist gave up after {MAX_ITERATIONS} rounds)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--model", default="Qwen3-30B-A3B")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--no-think", action="store_true", default=True, help="enable_thinking=false (default: on -- Qwen3 reasons by default, see README.md)")
    parser.add_argument("--think", dest="no_think", action="store_false", help="leave enable_thinking at the model's own default")
    args = parser.parse_args()

    extra_body = {"enable_thinking": False} if args.no_think else {}
    specialist_llm = ChatOpenAI(base_url=args.base_url, api_key="not-needed", model=args.model, temperature=0.1, max_tokens=args.max_tokens, seed=3, extra_body=extra_body).bind_tools([compute])

    delegated: list[str] = []

    @tool
    def delegate_to_specialist(task: str) -> str:
        """Hand a calculation task to a specialist agent that has a compute tool, and return its answer."""
        delegated.append(task)
        return run_specialist(specialist_llm, task)

    root_llm = ChatOpenAI(base_url=args.base_url, api_key="not-needed", model=args.model, temperature=0.1, max_tokens=args.max_tokens, seed=2, extra_body=extra_body).bind_tools([delegate_to_specialist])

    messages = [HumanMessage(TASK)]
    final_text = None
    for _ in range(MAX_ITERATIONS):
        resp = root_llm.invoke(messages)
        if not resp.tool_calls:
            final_text = resp.content
            break
        messages.append(resp)
        for call in resp.tool_calls:
            result = delegate_to_specialist.invoke(call["args"]) if call["name"] == "delegate_to_specialist" else f"error: unknown tool {call['name']!r}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    else:
        final_text = f"(root gave up after {MAX_ITERATIONS} rounds)"

    delegated_for_real = bool(delegated)
    correct = delegated_for_real and EXPECTED_ANSWER in final_text
    print(f"delegated to specialist: {delegated_for_real} (task: {delegated[0]!r})" if delegated else "delegated to specialist: False")
    print(f"root's final answer: {final_text}")
    print("PASS" if correct else "FAIL", f"-- expected {EXPECTED_ANSWER!r} in the final answer, reached only via real delegation")


if __name__ == "__main__":
    main()
