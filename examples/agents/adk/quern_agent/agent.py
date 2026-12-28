# ADK agent definition for `quern serve`, via ADK's own LiteLlm model
# wrapper pointed at quern's OpenAI-compatible endpoint instead of a real
# LLM provider. Discoverable by `adk web` (run from examples/agents/adk/,
# it lists this as "quern_agent") and imported directly by
# google_adk_chat.py for the non-interactive path.
#
# QUERN_BASE_URL / QUERN_MODEL come from examples/agents/.env (copy
# .env.example there) or real env vars, so this same package runs
# against a local quern serve or an SSH-tunneled remote pod without
# editing it -- see cloud/runpod/run_agent_qualification.sh (issue #128).
#
#   quern serve --model-dir models/Llama-3.2-1B-Instruct --port 8100
#   GOOGLE_API_KEY=unused adk web          # from examples/agents/adk/
#
# GOOGLE_API_KEY is required by ADK's own startup checks even though
# LiteLlm never uses it here -- any non-empty value works.
#
# `get_weather` (same stub as lc/langchain_tool_call.py's) is wired in
# so `adk web` can exercise tool calling interactively, not just plain
# chat. ADK's own executor loops tool calls automatically and has a
# confirmed failure mode on small models (see this directory's
# README.md, "A real limitation found while testing the full loop") --
# safe to try by hand in adk web (stop it from the UI if it loops), but
# google_adk_chat.py (used by cloud/runpod/run_agent_qualification.sh's
# *paid, unattended* pod run) wraps its own call in a wall-clock
# `timeout` for exactly this reason -- see that script's own comment.
#
# Confirmed live, both on this same plain single-turn prompt (it never
# mentions weather): on Llama-3.2-1B-Instruct, the model sometimes emits
# a JSON-shaped *string* resembling a tool call instead of a real
# structured one, and something downstream (litellm) adds a consistent
# ~43-44s of extra latency around that before still answering correctly
# -- confusion, not a loop. On Qwen2.5-0.5B-Instruct (the qualification
# script's own model), the opposite: the model actually calls
# `get_weather` (hallucinating a city, since none was given) and the
# round-trip genuinely completes -- but three identical local runs timed
# at 35s/36s/72s, real variance even without any failure.

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

# examples/agents/.env -- two levels up from this file (quern_agent/ -> adk/ -> agents/)
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

BASE_URL = os.environ.get("QUERN_BASE_URL", "http://127.0.0.1:8100/v1")
MODEL = os.environ.get("QUERN_MODEL", "Llama-3.2-1B-Instruct")

model = LiteLlm(
    model=f"openai/{MODEL}",  # the "openai/" prefix tells litellm to use the OpenAI-compatible path
    api_base=BASE_URL,
    api_key="not-needed",
    temperature=0.1,
    max_tokens=60,
    seed=2,
)


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"sunny in {city}"


root_agent = LlmAgent(
    name="quern_test_agent",
    model=model,
    instruction="You are terse.",
    tools=[get_weather],
)
