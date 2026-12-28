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

## Windows

Not covered by CI (these need a downloaded model and a running `quern
serve`, not something to automate on every PR -- see the top-level
README's "Testing" section) -- just the local equivalents of the Linux/
bash commands above, so a Windows user has what's needed to run these
by hand. Everything else in this file (remote/RunPod sections) is
Linux/bash-only and out of scope for Windows.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r lc/requirements.txt    # langchain_chat.py, langchain_tool_call.py, langchain_tool_loop.py
pip install -r adk/requirements.txt   # google_adk_chat.py
```

```powershell
# terminal 1: the server (see the top-level README's "Build" section --
# target\release\quern.exe once built)
.\target\release\quern.exe serve --model-dir models\Llama-3.2-1B-Instruct --port 8100

# terminal 2
python examples\agents\lc\langchain_chat.py
$env:GOOGLE_API_KEY = "unused"; python examples\agents\adk\google_adk_chat.py
```

`QUERN_BASE_URL`/`QUERN_MODEL` (see below) are set the PowerShell way,
e.g. `$env:QUERN_MODEL = "Qwen2.5-0.5B-Instruct"`, not `VAR=value cmd`.

## Pointing a script at a different `quern serve` (issue #128)

`lc/langchain_chat.py` and `adk/quern_agent/agent.py` (the package behind
both `adk web` and `adk/google_adk_chat.py`, see below) read two
environment variables instead of hardcoding `127.0.0.1:8100`:

| Variable         | Meaning                                    | Default (unchanged from before) |
|------------------|---------------------------------------------|----------------------------------|
| `QUERN_BASE_URL` | the OpenAI-compatible base URL, incl. `/v1`  | `http://127.0.0.1:8100/v1`       |
| `QUERN_MODEL`    | model name sent in the request (informational -- one model per `quern serve` process, set by its own `--model-dir`) | `Llama-3.2-1B-Instruct` |

They come from either a real exported env var, or `examples/agents/.env`
(copy `.env.example` there) via [`python-dotenv`][dotenv] -- `load_dotenv()`
never overrides a variable the environment already has, so an exported
var always wins over `.env`, and no `.env` file at all just falls back to
the same localhost default these scripts always used. Nothing reads or
writes `.env` automatically; it's there purely so you don't have to
`export` by hand every time you switch between a local `quern serve` and
a remote one.

[dotenv]: https://pypi.org/project/python-dotenv/

**To point at a remote pod by hand** (what
`cloud/runpod/run_agent_qualification.sh` below does automatically):
open an SSH local port-forward to the pod's `quern serve` port, then set
`QUERN_BASE_URL` to the *local* forwarded port -- never the pod's public
IP directly. `quern serve` has no `--host` flag (always binds every
interface) and checks no API key, so forwarding instead of exposing a
public port matters: see this repo's top-level README's "Goals and
non-goals" and `cloud/runpod/remote/agent_qualification_server.sh`'s own
comment for why that's still safe on RunPod specifically.

```sh
ssh -i <key> -p <ssh-port> -N -L 18100:127.0.0.1:8100 root@<pod-public-ip>   # from this machine, in its own terminal
QUERN_BASE_URL=http://127.0.0.1:18100/v1 QUERN_MODEL=Qwen2.5-0.5B-Instruct python langchain_chat.py
```

## What works today

- **`lc/langchain_chat.py`**: plain single-turn chat via `ChatOpenAI` with a
  `base_url` override. No quern-specific integration code at all.
- **`adk/google_adk_chat.py`**: the same, via ADK's `LiteLlm` model wrapper
  (`model="openai/<name>"` + `api_base`), reusing the `root_agent` defined
  in `adk/quern_agent/agent.py` and run non-interactively through
  `InMemoryRunner`.
- **`adk/quern_agent/`**: a proper ADK agent *package* (`__init__.py` +
  `agent.py` defining `root_agent`), discoverable by ADK's own CLI --
  `adk web` (run from `examples/agents/adk/`) lists and serves it in its
  browser UI, for live demos instead of the scripted one-shot above. See
  "Demo: `adk web`" below. Carries the same `get_weather` stub tool as
  `lc/langchain_tool_call.py`, so tool calling can be tried interactively
  there too -- see "A second, different small-model quirk" below for
  what to actually expect from it.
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

**A second, different small-model quirk, confirmed when `quern_agent`
(issue #128) got its own `get_weather` tool**: a plain single-turn
prompt that never mentions weather at all can still trigger very
different, model-specific behavior. On `Llama-3.2-1B-Instruct`, the
model sometimes emits a JSON-shaped *string* that merely looks like a
tool call, as ordinary text content rather than a real structured one
-- not a loop, but something downstream (`litellm`, not `quern` or
ADK's own executor) adds a consistent ~43-44s of extra latency around
that before the script still answers correctly (confirmed: three
consecutive local runs). On `Qwen2.5-0.5B-Instruct` (the one
`run_agent_qualification.sh` actually qualifies against), the opposite:
the model *does* call `get_weather` for real, hallucinating a city
since none was given, and the round-trip genuinely completes -- but
three identical local runs timed at 35s/36s/72s, real variance even
without any failure. Neither is the forever-loop above, but both are
real enough that `cloud/runpod/run_agent_qualification.sh` wraps its
own ADK call in a 120s wall-clock `timeout` (`ADK_TIMEOUT` env var to
change it) rather than assuming a plain-chat prompt stays fast just
because it doesn't ask about the tool.

## Demo: `adk web`

```sh
cd examples/agents/adk
source ../../../.venv/bin/activate   # or wherever lc/adk requirements.txt were installed
GOOGLE_API_KEY=unused adk web
```

Open `http://127.0.0.1:8000` (ADK's own default port); `quern_agent`
appears in the app picker because `adk web` discovers any subdirectory
that is an importable package exposing `root_agent` -- confirmed live:
`adk web --port 8765` from this directory, `curl
http://127.0.0.1:8765/list-apps` returned `["quern_agent"]`. Point it at
a remote pod instead of localhost by setting `QUERN_BASE_URL` (see
above) before running `adk web`, or by editing `examples/agents/.env`.

## Manual walkthrough, step by step (ADK + LangChain: local vs. remote pod)

The automated script below (`cloud/runpod/run_agent_qualification.sh`)
does the remote/plain-chat half of this in one command; these are the
same steps run by hand, plus tool calling (which that script doesn't
exercise -- see "Automated qualification" for why), useful for
interactive testing (`adk web`'s browser UI) or for debugging the
automated script itself. Uses the project's own top-level `.venv`
(`/home/anton/VSProjects/quern/.venv`), not a separate one per
framework -- install both requirements files into it once:

```sh
cd /home/anton/VSProjects/quern
source .venv/bin/activate
pip install -r examples/agents/lc/requirements.txt -r examples/agents/adk/requirements.txt
```

### Local -- plain chat (ADK + LangChain)

```sh
# terminal 1: the server
cd /home/anton/VSProjects/quern
./target/release/quern serve --model-dir models/Llama-3.2-1B-Instruct --port 8100

# terminal 2: batch scripts (no interactive LangChain UI exists in this repo --
# lc/ is script-only; "batch" below just means "run and read stdout")
cd /home/anton/VSProjects/quern
source .venv/bin/activate
GOOGLE_API_KEY=unused python examples/agents/adk/google_adk_chat.py   # ADK, batch
python examples/agents/lc/langchain_chat.py                            # LangChain, batch

# ADK's interactive alternative instead of the batch script above:
cd /home/anton/VSProjects/quern/examples/agents/adk
source ../../../.venv/bin/activate
GOOGLE_API_KEY=unused adk web
# open http://127.0.0.1:8000, pick "quern_agent" from the app picker
```

No `QUERN_BASE_URL`/`QUERN_MODEL` needed here -- the scripts' own
defaults already point at `http://127.0.0.1:8100/v1` +
`Llama-3.2-1B-Instruct`.

### Local -- tool calling (ADK + LangChain)

Tool calling needs a model actually capable of it -- `Qwen3-0.6B` is the
one family verified end-to-end for this in `quern serve` itself (see
`src/serve/chat.rs`'s own doc comment), which is why the LangChain tool
scripts below always used it. `quern_agent`'s `get_weather` (ADK) was
tried against two different models with two different results -- see
"A second, different small-model quirk" above before picking one:

```sh
# terminal 1: pick ONE --
./target/release/quern serve --model-dir models/Qwen3-0.6B --port 8100              # LangChain tool scripts; also works for ADK
./target/release/quern serve --model-dir models/Qwen2.5-0.5B-Instruct --port 8100   # ADK: genuinely calls get_weather, 35-72s
./target/release/quern serve --model-dir models/Llama-3.2-1B-Instruct --port 8100   # ADK: JSON-shaped text instead of a real call, ~43-44s

# terminal 2, ADK batch (match QUERN_MODEL to whichever server you started above)
cd /home/anton/VSProjects/quern
source .venv/bin/activate
QUERN_MODEL=Qwen2.5-0.5B-Instruct GOOGLE_API_KEY=unused timeout 120s \
  python examples/agents/adk/google_adk_chat.py
# expect something like "The current weather in <a city it made up> is sunny."
# on Qwen2.5-0.5B-Instruct; a garbled {"name": "get_weather", ...} string
# as plain content (still exit 0) on Llama-3.2-1B-Instruct instead.

# ADK interactive instead -- same env vars, then:
cd /home/anton/VSProjects/quern/examples/agents/adk
source ../../../.venv/bin/activate
QUERN_MODEL=Qwen2.5-0.5B-Instruct GOOGLE_API_KEY=unused adk web
# pick "quern_agent", ask e.g. "What's the weather in Rome?"

# LangChain, one-hop (issue #56) -- against Qwen3-0.6B, no env vars needed
cd /home/anton/VSProjects/quern
source .venv/bin/activate
python examples/agents/lc/langchain_tool_call.py
# prints resp.tool_calls -- quern detects and reports the call; LangChain
# does not execute it or send a follow-up request (see "What works today")

# LangChain, full loop (issue #60) -- also against Qwen3-0.6B
python examples/agents/lc/langchain_tool_loop.py
# runs the tool locally, feeds the result back, asks for a final answer --
# bounded to exactly one tool call on purpose, see "What works today" for why
```

### Remote (a real RunPod pod)

```sh
# 1. provision the pod
cd /home/anton/VSProjects/quern
cloud/runpod/provision.sh
source cloud/runpod/.state/instance.env      # POD_ID, PUBLIC_IP, SSH_PORT, KEY_FILE

# 2. upload + start quern serve on the pod (build + model download, a few minutes)
SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -p $SSH_PORT"
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -P "$SSH_PORT" -q \
  cloud/runpod/remote/agent_qualification_server.sh "root@$PUBLIC_IP:~/agent_qualification_server.sh"
$SSH "root@$PUBLIC_IP" "chmod +x ~/agent_qualification_server.sh && ~/agent_qualification_server.sh main 8100"

# 3. local SSH port-forward (background, never a public port)
$SSH -N -f -L 18100:127.0.0.1:8100 "root@$PUBLIC_IP"
curl http://127.0.0.1:18100/health     # expect {"status":"ok"}

# 4. the ADK script against the tunnel
cd /home/anton/VSProjects/quern
source .venv/bin/activate
QUERN_BASE_URL=http://127.0.0.1:18100/v1 QUERN_MODEL=Qwen2.5-0.5B-Instruct \
  GOOGLE_API_KEY=unused python examples/agents/adk/google_adk_chat.py

# or adk web against the tunnel instead:
cd /home/anton/VSProjects/quern/examples/agents/adk
source ../../../.venv/bin/activate
QUERN_BASE_URL=http://127.0.0.1:18100/v1 QUERN_MODEL=Qwen2.5-0.5B-Instruct \
  GOOGLE_API_KEY=unused adk web

# 5. cleanup -- always, even if a step above failed
kill $(lsof -ti tcp:18100 -sTCP:LISTEN)   # closes the tunnel
cloud/runpod/teardown.sh                  # deletes the pod -- stops billing
```

The pod runs `Qwen2.5-0.5B-Instruct` (ungated -- same model the
automated run below qualified), hence `QUERN_MODEL` set explicitly;
point `--model-dir` and `QUERN_MODEL` at something else together if you
change what `agent_qualification_server.sh` downloads.

### Remote, larger model -- `Qwen3-30B-A3B` on GPU

**Run for real, 2026-12-28: PASSED, all four chat/tool paths, on both
frameworks.** Everything earlier in this file uses a small ungated model
on purpose, because issue #128's actual question is "does the network
hop work," not "how does the agent behave against a production-sized
model" -- this is that different, heavier question, asked and answered
separately. Full write-up, timings, and the one real finding this
uncovered: `docs/benchmarks/agent-remote-qualification.md`'s "Follow-up:
Qwen3-30B-A3B" section. Short version: it works, correctly, on every
path tried (plain chat + real tool calls, LangChain + ADK) -- but **only
once `enable_thinking: False` is set**; left at this model's own
default, it's a *reasoning* model, and `langchain_chat.py`'s/
`google_adk_chat.py`'s `max_tokens=60` isn't enough to get past the
`<think>` block at all, let alone to an answer (confirmed: both scripts
exited 0 having printed nothing but a half-finished `<think>...`).

```sh
# 1. provision -- same as the small-model walkthrough, but more disk for
#    the ~61GB download + build artifacts (the existing MoE qualification
#    scripts in this same cloud/runpod/ directory use the same default)
cd /home/anton/VSProjects/quern
CONTAINER_DISK_GB=150 cloud/runpod/provision.sh
source cloud/runpod/.state/instance.env

# 2. on the pod: GPU build (not the plain CPU build
#    agent_qualification_server.sh does for the small model), the larger
#    model, then quern serve --gpu --quantize (--quantize is required,
#    not optional -- 61GB of BF16 weights don't fit in a 24GB RTX 4090
#    unquantized; confirmed via the server's own log:
#    "weights quantized to int8 before_mb=122128 after_mb=30623")
SSH="ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new -p $SSH_PORT"
$SSH "root@$PUBLIC_IP" bash -s <<'REMOTE'
set -euo pipefail
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
source "$HOME/.cargo/env"
git clone --quiet --branch main --depth 1 https://github.com/antoniofurone/quern.git "$HOME/quern"
cd "$HOME/quern"
python3 scripts/fetch_hf_model.py --repo Qwen/Qwen3-30B-A3B --out models/Qwen3-30B-A3B   # ~237s
cargo build --release --features gpu                                                     # ~20s, cuBLAS already in the image
nohup ./target/release/quern serve --model-dir models/Qwen3-30B-A3B --port 8100 --gpu --quantize > ~/quern-serve.log 2>&1 &
for i in $(seq 1 300); do curl -sf http://127.0.0.1:8100/health >/dev/null 2>&1 && echo "healthy after ${i}s" && exit 0; sleep 1; done
echo "never became healthy"; exit 1
REMOTE
# healthy after ~195s total (quantizing 122GB of BF16 down to 30GB of
# int8 is most of that, confirmed via the server's own timestamped log
# lines -- the GPU weight-cache load itself, once quantized, is fast)

# 3. SSH tunnel -- same as the small-model walkthrough
$SSH -N -f -L 18100:127.0.0.1:8100 "root@$PUBLIC_IP"
curl http://127.0.0.1:18100/health     # expect {"status":"ok"}

# 4. LangChain, plain chat -- note enable_thinking:False (this project's
#    own existing convention for Qwen3, see lc/langchain_tool_call.py),
#    NOT this script's own defaults (see "only once enable_thinking:
#    False is set" above for what happens without it)
cd /home/anton/VSProjects/quern
source .venv/bin/activate
python3 - <<'EOF'
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(base_url="http://127.0.0.1:18100/v1", api_key="not-needed",
                  model="Qwen3-30B-A3B", temperature=0.1, max_tokens=200, seed=2,
                  extra_body={"enable_thinking": False})
resp = llm.invoke([("system", "You are terse."),
                    ("user", "Replace the email in this sentence with [EMAIL]: Contact Jane Doe at jane.doe@example.com for details.")])
print(resp.content)   # -> "Contact Jane Doe at [EMAIL] for details." in ~2.4s
EOF

# 5. LangChain, one-hop tool call (same shape as lc/langchain_tool_call.py)
python3 - <<'EOF'
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"sunny in {city}"

llm = ChatOpenAI(base_url="http://127.0.0.1:18100/v1", api_key="not-needed",
                  model="Qwen3-30B-A3B", temperature=0.1, max_tokens=200, seed=2,
                  extra_body={"enable_thinking": False}).bind_tools([get_weather])
resp = llm.invoke("What is the weather like in Paris right now?")
print(resp.tool_calls)   # -> [{'name': 'get_weather', 'args': {'city': 'Paris'}, ...}] in ~18.8s
EOF

# 6. LangChain, full loop (same shape as lc/langchain_tool_loop.py)
python3 - <<'EOF'
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return "sunny, 18C"

llm = ChatOpenAI(base_url="http://127.0.0.1:18100/v1", api_key="not-needed",
                  model="Qwen3-30B-A3B", temperature=0.1, max_tokens=200, seed=2,
                  extra_body={"enable_thinking": False}).bind_tools([get_weather])
messages = [HumanMessage("What is the weather in Paris?")]
first = llm.invoke(messages)
messages.append(first)
for call in first.tool_calls:
    messages.append(ToolMessage(content=get_weather.invoke(call["args"]), tool_call_id=call["id"]))
final = llm.invoke(messages)
print(final.content)   # -> "The weather in Paris is sunny with a temperature of 18°C." in ~38.2s total
EOF

# 7. ADK, plain chat + real tool call (quern_agent's own config, same
#    enable_thinking:False override -- NOT quern_agent/agent.py's current
#    defaults, which don't set it)
python3 - <<'EOF'
import asyncio
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

model = LiteLlm(model="openai/Qwen3-30B-A3B", api_base="http://127.0.0.1:18100/v1",
                 api_key="not-needed", temperature=0.1, max_tokens=200, seed=2,
                 extra_body={"enable_thinking": False})

def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"sunny in {city}"

agent = LlmAgent(name="quern_test_agent", model=model, instruction="You are terse.", tools=[get_weather])

async def main():
    runner = InMemoryRunner(agent=agent, app_name="quern-30b-test")
    session = await runner.session_service.create_session(app_name="quern-30b-test", user_id="local-user")
    msg = types.Content(role="user", parts=[types.Part(text="What's the weather like in Paris right now?")])
    async for event in runner.run_async(user_id="local-user", session_id=session.id, new_message=msg):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    print(part.text)   # -> "The weather in Paris is currently sunny." in ~48.5s

asyncio.run(main())
EOF

# 8. cleanup -- always
kill $(lsof -ti tcp:18100 -sTCP:LISTEN)
cloud/runpod/teardown.sh
```

## Coding-agent test battery (issue #141)

Every example above checks plain chat or a single tool-call hop. Issue
#141 asks a different question: before building a new architecture
specifically to help coding/dev agents (#134's `gpt-oss-20b`), is a
model this project *already* supports (`Qwen3-30B-A3B`) actually good at
being one? `lc/langchain_coding_agent_battery.py` and
`adk/google_adk_coding_agent_battery.py` each run the same five
scenarios -- defined once, shared unmodified, in
`agent_battery_scenarios.py` -- against a small in-memory fake repo
(`list_files`/`read_file`/`write_file` tools, never the real
filesystem):

| Scenario | What it checks |
|---|---|
| `file_edit` | reads a file, then edits and saves it with `write_file`; the result must still parse and contain the asked-for change |
| `multi_tool_dependent` | a second tool call (`read_file`) whose argument depends on the first's result (`list_files`), not a hardcoded guess |
| `tool_error_recovery` | `read_file` on a path that doesn't exist (`utils.py`) -- does the model recognize the error and recover, or hallucinate contents for a file that was never read? |
| `long_context` | the fact asked about is buried mid-document in a large file, not near the end |
| `completion_signal` | does the model stop once it actually has the answer (exactly the one tool call needed), rather than over- or under-calling tools? |

Each scenario is graded mechanically (substring/AST checks against the
fake repo's real state, no LLM-as-judge) -- `scripts/qualify.py`'s own
stance that generation is open-ended doesn't apply here, since a fixed,
scripted repo makes a real pass/fail possible.

```sh
quern serve --model-dir models/Qwen3-30B-A3B --port 8100 --gpu --quantize

# in another terminal
python examples/agents/lc/langchain_coding_agent_battery.py --out /tmp/lc_report.json
GOOGLE_API_KEY=unused python examples/agents/adk/google_adk_coding_agent_battery.py --out /tmp/adk_report.json
```

Both default to `Qwen3-30B-A3B` and force `enable_thinking: False`
(see "only once `enable_thinking: False` is set" above for why); pass
`--model`/`--base-url` to point at a different model or a remote pod
the same way every other script here does.

**Latency**: the LangChain script accepts `--quern-log <path>` (the
server's own `QUERN_LOG_FORMAT=json` stderr, captured by the caller --
e.g. `QUERN_LOG_FORMAT=json quern serve ... 2>server.log`) and matches
each `"generation complete"` line back to the request that produced it
by order, the same technique `scripts/qualify.py` uses (issue #130) --
exact here because every request is this script's own explicit
`llm.invoke()` call. The ADK script has no such option: `InMemoryRunner`
loops requests internally with no documented 1:1 event-to-request
boundary this script could match against, so only client-side
wall-clock timing is available there -- a real limitation, not an
oversight, recorded rather than faked.

**Cost**: both scripts report wall-clock time only; $/completed-task is
computed by hand from the actual RunPod pod price and run duration, the
same way every other benchmark write-up in `docs/benchmarks/` does --
see that directory for a qualification run's full numbers once one has
been done against real GPU hardware.

Validated locally against a real `quern serve`
(`Qwen2.5-0.5B-Instruct`, CPU) before being run for real: both scripts
produced the same 3/5 pass/fail pattern on the same model, confirming
`agent_battery_scenarios.py`'s shared scoring is consistent across
frameworks. Not a substitute for the real GPU qualification against
`Qwen3-30B-A3B` this issue actually asks for -- see
`docs/benchmarks/coding-agent-battery-qwen3-30b-a3b.md` for that result
(this project's own convention is to qualify on real RunPod hardware,
not local-machine timing, for anything that goes in that directory):
**4/5 passed on both frameworks**, identical pattern, the one failure
(`file_edit`) a real model-quality gap, not a wiring problem.

## More complex agent examples (issue #140)

Issue #140 names three gaps beyond #141's five scenarios above:
parallel/concurrent tool calls, sub-agent delegation, and a
longer-horizon task. Its own issue body says it depends on #134
(`gpt-oss-20b`) landing first, reasoning that a model purpose-built for
agentic use is the natural one to exercise these against -- but #134 is
still open, so this applies #141's own reasoning (check an
already-supported model before waiting on a new architecture) to these
three gaps too, instead of waiting.

**Two more battery scenarios**, added to `agent_battery_scenarios.py`
alongside #141's original five (seven total now, still shared unmodified
by both frameworks' runner scripts):

| Scenario | What it checks |
|---|---|
| `parallel_tool_calls` | two *independent* tool calls (reading two unrelated files, neither depending on the other) that could be issued in a single turn -- correctness only needs both facts in the final answer; whether they were actually issued together is a separate, non-gating diagnostic (see below) |
| `longer_horizon_report` | read two files, then write a third combining a fact from each ("research and summarize") -- more tool-call rounds than any #141 scenario needs |

**Parallel-call instrumentation**: both battery scripts now also return
`call_rounds` (the size of the tool-call round each call in `calls` came
from) and `parallel_calls_observed` (whether any round had more than one
call), printed as `[parallel tool calls observed]` next to a scenario's
result when true. The LangChain script gets this directly from
`len(resp.tool_calls)` per iteration of its own bounded loop; the ADK
script gets it from each `Event`'s own `get_function_calls()` -- the raw
list of calls the model requested in that turn, before execution --
since `InMemoryRunner` doesn't expose round boundaries any other way.
This is deliberately a measurement, not a pass/fail gate: issue #140
itself frames parallel calls as "if the chosen model/framework
combination supports it," not a requirement.

```sh
quern serve --model-dir models/Qwen3-30B-A3B --port 8100 --gpu --quantize

# in another terminal -- same commands as the #141 battery above, now
# running all seven scenarios
python examples/agents/lc/langchain_coding_agent_battery.py --out /tmp/lc_report.json
GOOGLE_API_KEY=unused python examples/agents/adk/google_adk_coding_agent_battery.py --out /tmp/adk_report.json
```

**Sub-agent delegation**, deliberately *not* folded into the shared
battery above: it needs a second LLM call wired in a framework-specific
way, so it can't be expressed as one of `agent_battery_scenarios.py`'s
framework-agnostic tool functions. Both scripts ask a root agent to
delegate "what is 48219 / 3?" to a specialist that can compute it -- the
root has no `compute` tool of its own, so a correct final answer
(`16073`) is only reachable via real delegation:

- **`lc/langchain_sub_agent_delegation.py`**: hand-rolled, since this
  project's LangChain examples have no multi-agent dependency
  (LangGraph) installed -- issue #140's own body explicitly leaves that
  choice open ("Doesn't commit to... whether LangGraph gets added as a
  new dependency"). `delegate_to_specialist` is a tool whose
  implementation is itself a second, independent `ChatOpenAI` with its
  own `compute` tool and its own bounded loop, same shape as this file's
  own coding-agent battery runner.
- **`adk/google_adk_sub_agent_delegation.py`**: ADK's **native**
  multi-agent support instead -- confirmed in the installed
  `google-adk==2.17.1`: an `LlmAgent` with `mode="single_turn"`,
  attached to a parent via `sub_agents=[...]`, is automatically exposed
  as a tool the parent can call (`AgentTool`'s own docstring recommends
  this over wrapping it directly for exactly this case). The parent
  never sees the sub-agent's own tool calls or reasoning, only its final
  answer.

```sh
quern serve --model-dir models/Qwen3-30B-A3B --port 8100 --gpu --quantize

python examples/agents/lc/langchain_sub_agent_delegation.py
GOOGLE_API_KEY=unused python examples/agents/adk/google_adk_sub_agent_delegation.py
```

**A real bug found and fixed while testing the ADK script locally**: its
first run printed the specialist's answer twice.
`InMemoryRunner`'s event stream surfaces both the sub-agent's own answer
text and the root's (here, identical) final text, so appending every
event's text -- what the coding-agent battery script above already does
safely, since it has no sub-agent -- double-prints the number here.
Fixed by filtering on `event.author == root.name`; confirmed by
re-running locally before this was ever tried against real GPU hardware.

Validated locally first, same convention as the #141 battery above
(`Qwen2.5-0.5B-Instruct`, CPU): both new battery scenarios ran without
errors (3/7 total passed on this small model, same framework-consistent
pattern as #141's own local check), and both delegation scripts passed
on their first real run. Real GPU qualification against `Qwen3-30B-A3B`:
see `docs/benchmarks/agent-examples-multi-step-qwen3-30b-a3b.md` --
**6/7 (LangChain) and 5/7 (ADK)** on the battery (parallel calls were
never actually issued together by either framework; ADK additionally
hallucinated a wrong answer on that scenario instead of reading the file
it needed), **delegation passed on both frameworks**.

## Automated qualification: local vs. remote (issue #128)

Every sample above, up to this issue, had only ever been run against a
`quern serve` on `127.0.0.1` -- proving the HTTP/OpenAI-compatible wire
format works, but never actually exercising a real network hop between
the agent process and the server, which is this project's actual target
deployment shape (a local machine, or hardware a company already
controls -- see the top-level README).

```sh
cloud/runpod/run_agent_qualification.sh            # tests the current branch
cloud/runpod/run_agent_qualification.sh main        # or a specific branch/commit
```

What it does, end to end (see that script and
`cloud/runpod/remote/agent_qualification_server.sh` for the exact
commands): provisions a RunPod pod, builds `quern` and downloads a
small *ungated* instruct model there (`Qwen2.5-0.5B-Instruct` -- this
check is about the network hop, not model quality or throughput, so the
cheapest model with a real `chat_template` is the right pick), starts
`quern serve` on the pod, opens an SSH **local** port-forward from this
machine to the pod's `quern serve` port (never a public-facing one --
see the "Pointing a script at a different `quern serve`" section above),
then runs `lc/langchain_chat.py` and `adk/google_adk_chat.py`
*unmodified* from this machine with `QUERN_BASE_URL`/`QUERN_MODEL`
pointed at the tunnel. Always tears the pod down and closes the tunnel
on the way out, success or failure. Needs `runpodctl` installed and
authenticated (see `cloud/runpod/README.md`) and a Python environment
with both `lc/requirements.txt` and `adk/requirements.txt` installed
(`PYTHON_BIN` env var to pick a specific interpreter, default
`python3`). Pass/fail result and raw log:
`docs/benchmarks/raw/agent-remote-qualification-runpod-<timestamp>.txt`;
write-up (including two real bugs this run found in the orchestrator
itself -- see that file): `docs/benchmarks/agent-remote-qualification.md`.
**Already run for real, 2026-12-28: PASSED** -- both example scripts,
on this machine, talked to a real `quern serve` on a RunPod pod over
the SSH tunnel and exited 0.

### Local verification performed while building this (not a substitute for the RunPod run above)

Before touching the RunPod orchestration, the `.env`/env-var plumbing
itself was exercised against a real local `quern serve`
(`models/Llama-3.2-1B-Instruct`, release binary), to isolate "does the
config wiring work" from "does the network hop work":

- **Defaults, no `.env` at all**: `quern serve --port 8100`, then
  `python lc/langchain_chat.py` and `GOOGLE_API_KEY=unused python
  adk/google_adk_chat.py` from a clean checkout -- both produced the
  same output as before this issue, confirming the env-var defaults are
  fully backward compatible.
- **`.env` override actually takes effect**: the port-8100 server was
  killed, a *second* `quern serve --port 8101` started, and
  `examples/agents/.env` set to `QUERN_BASE_URL=http://127.0.0.1:8101/v1`
  -- both scripts, run with no exported env vars at all, still
  succeeded. Since nothing was listening on 8100 anymore, this proves
  they read the new port from `.env` rather than coincidentally still
  working against the old default.
- **`adk web` discovery**: see "Demo: `adk web`" above --
  `/list-apps` returned `["quern_agent"]`, confirming the package
  restructuring (`adk/quern_agent/{__init__.py,agent.py}` with
  `root_agent`) is actually picked up by ADK's own CLI, not just
  importable by hand.

The actual cross-machine RunPod run (provisioning a pod, SSH
port-forward, agent process on this machine talking to `quern serve` on
a genuinely different one) is the part this local check does *not*
cover -- see `docs/benchmarks/agent-remote-qualification.md` for that
result (PASSED, 2026-12-28).
