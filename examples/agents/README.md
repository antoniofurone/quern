# Agent framework samples

Minimal scripts showing `quern serve` (issue #6) used as a drop-in backend
for real agent frameworks, instead of a cloud LLM provider -- the whole
point of exposing an OpenAI-compatible HTTP API in the first place. Each
one was actually run against a real `quern serve` process and a real
downloaded model before being committed here, not written from the
frameworks' docs alone.

## Setup

Scripts are grouped one subdirectory per agent framework (`lc/` for
LangChain, `adk/` for Google ADK), each with its own `requirements.txt` —
install only the one for the framework you're trying:

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r lc/requirements.txt    # langchain_chat.py, langchain_tool_call.py, langchain_tool_loop.py
pip install -r adk/requirements.txt   # google_adk_chat.py
```

In another terminal, start the server each sample points at (adjust
`--model-dir` and the port in the script if you use a different one;
`quern` here means the built binary — see the top-level README's
"Build" section if `quern: command not found`):

```sh
./target/release/quern serve --model-dir models/Llama-3.2-1B-Instruct --port 8100   # langchain_chat.py, google_adk_chat.py
./target/release/quern serve --model-dir models/Qwen3-0.6B --port 8100              # langchain_tool_call.py, langchain_tool_loop.py
```

Both model dirs need a real `chat_template` published (an instruct/chat
repo, not a base one) -- `quern serve` refuses to start otherwise. See the
top-level README's "Generating text" section for how to download one.

## What works today

- **`lc/langchain_chat.py`**: plain single-turn chat via `ChatOpenAI` with a
  `base_url` override. No quern-specific integration code at all.
- **`adk/google_adk_chat.py`**: the same, via ADK's `LiteLlm` model wrapper
  (`model="openai/<name>"` + `api_base`).
- **`lc/langchain_tool_call.py`**: tool calling (issue #56) via
  `.bind_tools()` -- one request, one response, `resp.tool_calls` already
  parsed. This is the one-hop case: quern detects the tool call and
  reports it; LangChain does *not* execute it or send a follow-up request.
- **`lc/langchain_tool_loop.py`**: the full loop (issue #60) -- the model
  calls a tool, the script runs it locally, the result is fed back as a
  new turn, and a *second* request asks the model to continue. Bounded to
  exactly one tool call on purpose, not an open-ended agent loop -- see
  below for why.

## A real limitation found while testing the full loop

This was confirmed broken before #60, by actually running
`google.adk.agents.LlmAgent(tools=[...])` through `InMemoryRunner` (which
attempts exactly this loop automatically): the first hop succeeded (quern
correctly returned the tool call), but the framework's follow-up request
-- an `assistant` turn with a tool call (`content: null`) plus a
`tool`-role result turn -- failed against quern's server with:

```
litellm.BadRequestError: OpenAIException - ogni messaggio deve avere un campo 'content' stringa
```

Issue #60 fixed this: `POST /v1/chat/completions` now accepts a full
ordered `messages` array (`chat::ChatTemplate::render` was extended to
match), confirmed by re-running the exact same ADK script -- the request
that used to 400 now returns 200 with the tool call correctly detected,
every time.

**What's still a real limit, though, confirmed the same way**: letting
ADK's own executor keep looping freely (rather than bounding it to one
round, like `lc/langchain_tool_loop.py` does) can run forever against a
small model (Qwen3-0.6B, Llama-3.2-1B) that never settles on a final
answer instead of calling the tool again -- the request/response plumbing
keeps working correctly on every single turn (always 200, always a
correctly detected call), the model itself just doesn't stop. This is a
model-quality limit of these small checkpoints, not something `quern
serve` enforces or could fix by changing the server -- a larger or better
agentic-tuned model would be expected to actually terminate the loop.
