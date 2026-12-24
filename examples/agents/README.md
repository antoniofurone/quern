# Agent framework samples

Minimal scripts showing `quern serve` (issue #6) used as a drop-in backend
for real agent frameworks, instead of a cloud LLM provider -- the whole
point of exposing an OpenAI-compatible HTTP API in the first place. Each
one was actually run against a real `quern serve` process and a real
downloaded model before being committed here, not written from the
frameworks' docs alone.

## Setup

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

In another terminal, start the server each sample points at (adjust
`--model-dir` and the port in the script if you use a different one):

```sh
quern serve --model-dir models/Llama-3.2-1B-Instruct --port 8100   # langchain_chat.py, google_adk_chat.py
quern serve --model-dir models/Qwen3-0.6B --port 8100              # langchain_tool_call.py
```

Both model dirs need a real `chat_template` published (an instruct/chat
repo, not a base one) -- `quern serve` refuses to start otherwise. See the
top-level README's "Generating text" section for how to download one.

## What works today

- **`langchain_chat.py`**: plain single-turn chat via `ChatOpenAI` with a
  `base_url` override. No quern-specific integration code at all.
- **`google_adk_chat.py`**: the same, via ADK's `LiteLlm` model wrapper
  (`model="openai/<name>"` + `api_base`).
- **`langchain_tool_call.py`**: tool calling (issue #56) via
  `.bind_tools()` -- one request, one response, `resp.tool_calls` already
  parsed. This is the one-hop case: quern detects the tool call and
  reports it; LangChain does *not* execute it or send a follow-up request.

## What doesn't work yet, and why

A full agent-executor loop -- the model calls a tool, the framework runs
it locally, the result is appended to the conversation, and a *second*
request asks the model to continue -- does not work yet, confirmed by
actually trying it (`google.adk.agents.LlmAgent` with `tools=[...]` run
through `InMemoryRunner`, which does attempt this loop automatically).
The first hop succeeds (quern correctly returns the tool call), but the
framework's second request fails against quern's server with:

```
litellm.BadRequestError: OpenAIException - ogni messaggio deve avere un campo 'content' stringa
```

This is `quern serve`'s own deliberate restriction, not a framework bug:
`POST /v1/chat/completions` accepts at most one `system` message and one
`user` message in this version (see `server.rs`'s module doc comment) --
an `assistant` turn with a tool call (`content: null`) or a `tool`-role
result turn is rejected outright, rather than silently mishandled, because
`chat::ChatTemplate::render` itself only ever builds a single-user-turn
prompt today. Supporting a real multi-turn loop needs that extended first,
and is tracked against issue #20 (serving a real conversation across
requests is itself a concurrency/state question, not just a chat.rs one).

Until then: tool definitions + single-hop detection work (see
`langchain_tool_call.py`); the framework executing the tool and continuing
the conversation on its own does not.
