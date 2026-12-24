# Tool calling against `quern serve` (issue #56's detection, exposed over
# HTTP by #6) via LangChain's `.bind_tools()`. One request/response only --
# LangChain sends the tool definition, quern's response already carries
# `resp.tool_calls` if the model called it. This does NOT execute the tool
# or continue the conversation: see README.md in this directory for why a
# full agent-executor loop (LangGraph's, ADK's) doesn't work yet.
#
#   quern serve --model-dir models/Qwen3-0.6B --port 8100
#   python langchain_tool_call.py

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"sunny in {city}"


llm = ChatOpenAI(
    base_url="http://127.0.0.1:8100/v1",
    api_key="not-needed",
    model="Qwen3-0.6B",
    temperature=0.1,
    max_tokens=60,
    seed=2,
    # Qwen3 is a reasoning model (issue #54): skips the <think> block so
    # the tool call comes back directly instead of spending the whole
    # --max_tokens budget thinking. No effect on a non-reasoning family.
    extra_body={"enable_thinking": False},
).bind_tools([get_weather])

resp = llm.invoke("What is the weather like in Paris right now?")
print("content:", repr(resp.content))
print("tool_calls:", resp.tool_calls)
