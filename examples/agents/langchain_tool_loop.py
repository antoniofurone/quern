# A full, bounded tool-execution loop against `quern serve` (issue #60):
# the model calls a tool, this script runs it locally, the result is fed
# back as a new turn, and a *second* request asks the model to continue --
# exactly the loop issue #6's first version could not do (it rejected any
# request with more than one system+user message). Bounded to one tool
# call on purpose, not an open-ended agent loop: a small model (Qwen3-0.6B
# here) can keep calling the same tool instead of answering if left to
# loop freely -- that's a model-quality limit, not something quern's
# server enforces or needs to guard against itself.
#
#   quern serve --model-dir models/Qwen3-0.6B --port 8100
#   python langchain_tool_loop.py

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return "sunny, 18C"


llm = ChatOpenAI(
    base_url="http://127.0.0.1:8100/v1",
    api_key="not-needed",
    model="Qwen3-0.6B",
    temperature=0.1,
    max_tokens=60,
    seed=2,
    extra_body={"enable_thinking": False},
).bind_tools([get_weather])

messages = [HumanMessage("What is the weather in Paris?")]
first = llm.invoke(messages)
print("tool call:", first.tool_calls)

messages.append(first)
for call in first.tool_calls:
    result = get_weather.invoke(call["args"])
    messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

final = llm.invoke(messages)
print("final answer:", final.content)
