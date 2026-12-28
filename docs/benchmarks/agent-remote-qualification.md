# Local agent examples against `quern serve` on a real remote pod (issue #128)

**Status: PASSED, on a real RunPod pod, 2026-12-28.** A real agent
process on this dev machine (both `lc/langchain_chat.py` and
`adk/google_adk_chat.py`) talked to a real `quern serve` on a genuinely
different machine, over an SSH tunnel, round-trip, both exiting 0.

## Question being answered

Every `examples/agents/` sample up to this issue had only ever been run
against a `quern serve` on `127.0.0.1` -- the same machine as the agent
script. That proves the HTTP/OpenAI-compatible wire format works, but
never actually exercises a real network hop between the agent process
and `quern serve`, which is the actual target deployment shape this
project's own README describes ("a local machine, or hardware a company
already controls"). Not a throughput or correctness-of-generation
benchmark -- a connectivity/wiring check, same pattern as
`gpu-offload-cuda.md`: pass/fail, nothing timed.

## Two real bugs found while actually running this (not hypothetical)

Both surfaced only because the orchestrator was actually run end to end
against a real pod, not just read -- exactly the kind of thing a dry
code review misses:

1. **`run_agent_qualification.sh` reused one option string for both
   `ssh` and `scp`.** `ssh`'s port flag is `-p`; `scp`'s is `-P`
   (capital) -- passing `-p $SSH_PORT` to `scp` made it parse `-p` as
   "preserve timestamps" and `$SSH_PORT`'s value (`32835`) as a
   filename, failing with `scp: stat local "32835": No such file or
   directory`. Fixed by giving `scp` its own `$SCP_OPTS` with `-P`,
   matching the convention every other `cloud/runpod/run_*.sh` script
   already uses (they never shared one option string between the two
   commands either -- this file's first version regressed that on a
   fresh write, not a pattern it copied wrong from them).
2. **`provision.sh`'s pod-create step failed silently once**, with no
   error text printed before `set -e` exited the script -- a first
   `bash cloud/runpod/provision.sh` run produced no pod and no visible
   cause, while running the identical `runpodctl pod create` command
   directly (and a second `provision.sh` run moments later) both
   succeeded normally. Never root-caused -- did not reproduce on retry,
   and `provision.sh` itself is unchanged by this issue -- recorded here
   so a repeat isn't mistaken for the `-p`/`-P` bug above or for the
   `runpodctl doctor` false alarm below.

Also recorded from the same debugging: diagnosing bug #2 above meant
invoking `provision.sh`/`runpodctl pod create` directly a couple of
times outside the orchestrator, which created two short-lived pods
before the one the qualification itself actually ran on (the very
first orchestrator attempt that hit bug #2 did *not* leave a pod behind
-- `runpodctl pod list` came back `[]` right after that failure, before
any manual debugging started). Both debugging pods were deleted
(`runpodctl pod delete`) within roughly 30 seconds of creation,
confirmed via `runpodctl pod list` → `[]` afterward -- a few cents at
most, called out here rather than left implicit, consistent with this
project's own cost/safety documentation habit elsewhere in
`cloud/runpod/`.

## False-alarm blocker (RunPod auth) -- worth recording anyway

`runpodctl doctor` on this machine reports:

```json
{"checks":[{"name":"api_key","status":"pass"},{"name":"api_connectivity","status":"fail","error":"api request failed: api request failed with status 401"}]}
```

That reads like an expired/revoked key, but the key wasn't due to expire
until 2027-01-28 and real pod operations with it succeed regardless:
`runpodctl pod list` → `[]` (a real, successful empty-list response, not
an error) and `runpodctl gpu list` → a full real GPU/pricing listing.
`doctor`'s own `api_connectivity` check evidently hits a different (and
apparently flakier) endpoint than the ones `pod create`/`pod
list`/`pod delete` use -- not a real blocker. Lesson: trust an actual
`pod list`/`gpu list` call over `doctor`'s verdict for this CLI.

## What the run covers

- **Automated qualification** (`cloud/runpod/run_agent_qualification.sh`
  + `cloud/runpod/remote/agent_qualification_server.sh`): provisions a
  pod, builds `quern`, downloads `Qwen2.5-0.5B-Instruct` (ungated, small
  -- this tests the serving/networking path, not model quality or
  throughput), starts `quern serve` there, opens an SSH **local**
  port-forward from this dev machine to the pod's `quern serve` port
  (never a public-facing port -- `quern serve` checks no API key, and
  this project's own README's "Goals and non-goals" says it's never
  meant to be exposed as a public API; RunPod has no per-port firewall,
  so the pod is created with only `22/tcp` requested and the agent port
  is reachable solely through the already-authenticated SSH tunnel, same
  posture `cloud/runpod/README.md` already documents for every other
  qualification run on this platform), then runs
  `examples/agents/lc/langchain_chat.py` and
  `examples/agents/adk/google_adk_chat.py` -- unmodified in intent, the
  exact scripts that already run against localhost -- from this machine
  against the tunneled endpoint.
- **`adk web` support**: `examples/agents/adk/quern_agent/` is now a
  proper ADK agent package (`__init__.py` + `agent.py` defining
  `root_agent`), discoverable by `adk web`'s own CLI for demo use, not
  just the automated check above. Confirmed locally: `adk web --port
  8765` → `curl http://127.0.0.1:8765/list-apps` → `["quern_agent"]`.
  Parameterized via `QUERN_BASE_URL`/`QUERN_MODEL` (env var or
  `examples/agents/.env`), so the same package points at `127.0.0.1` or
  a tunneled remote pod without editing any file.

## Result

- Date: 2026-12-28
- Pod: `2gs8r4pmf3eeuf`, RTX 4090, Secure Cloud,
  `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` image, via
  `cloud/runpod/` (GPU unused for this check -- `cargo build --release`,
  no `--features gpu`; this is a networking/wiring check, not a
  compute one)
- Branch/commit tested: `main` (this issue changes only
  `examples/agents/` and `cloud/runpod/`, nothing in `src/`, so there
  was nothing serve-side to test from the feature branch itself;
  qualifying `main`'s `quern serve` through the new tunnel plumbing
  answers the actual question)
- Model: `Qwen2.5-0.5B-Instruct` (ungated, downloaded fresh on the pod,
  no HF token needed)
- `lc/langchain_chat.py` against the tunnel: **PASS**, exit 0. Output:
  `Replace the email in this sentence with [EMAIL]: Contact Jane Doe at
  jane.doe@example.com for details.` (the tiny model didn't actually
  perform the substitution -- a model-quality quirk of this checkpoint,
  not a wiring failure; the request/response round-trip through the
  tunnel is what this run is qualifying, and it worked)
- `adk/google_adk_chat.py` against the tunnel: **PASS**, exit 0. Same
  output as above, confirming `quern_agent`'s `root_agent` package
  (used by both `adk web` and this script) works identically over the
  tunnel as it does against localhost.
- Raw log: `docs/benchmarks/raw/agent-remote-qualification-runpod-20261228T073207Z.txt`
- Cost: pod ran ~2.5 minutes at $0.89/hr (≈$0.04), terminated
  immediately after both scripts completed (`runpodctl pod delete
  2gs8r4pmf3eeuf`, confirmed via `runpodctl pod list` → `[]`); see
  "Two real bugs found" above for the extra few cents spent debugging
  before this run.
- Ran via a manual replay of `run_agent_qualification.sh`'s own steps
  (provision, upload+run `remote/agent_qualification_server.sh`, open
  the SSH tunnel, run both example scripts with `QUERN_BASE_URL`/
  `QUERN_MODEL` exported, teardown) rather than the script invoked
  as one command, specifically so the already-provisioned pod from
  debugging bug #2 didn't go to waste. The script itself (now with the
  `-p`/`-P` fix) should reproduce this exact sequence end to end on a
  future run.
- **Timeline note**: this PASS was recorded *before* `quern_agent` got
  its `get_weather` tool (added afterward, same issue). A future re-run
  of `run_agent_qualification.sh` will exercise the agent with that tool
  attached and should expect meaningfully higher and more variable
  `adk/google_adk_chat.py` latency as a result -- confirmed locally at
  35s/36s/72s for this exact prompt on `Qwen2.5-0.5B-Instruct` once the
  tool was in place (see `examples/agents/README.md`'s "A second,
  different small-model quirk"), still a correct exit 0 each time, not
  a regression. The script now wraps that call in a 120s `timeout`
  specifically because of this finding.

## Follow-up: `Qwen3-30B-A3B` on GPU (production-sized model, not just wiring)

**Status: PASSED, all four chat/tool paths, on a real RunPod GPU pod,
2026-12-28.** A deliberately separate question from the PASS above:
that run answers "does the network hop work" with the cheapest model
that has a real `chat_template`; this one asks "does the agent actually
behave correctly against a production-sized model," which needs a real
GPU and a real 30B-class checkpoint to mean anything. Both LangChain and
ADK, both plain chat and real tool calling, all four exited correctly
with correct answers.

### Setup

- Pod: RTX 4090, Secure Cloud, same image as every other `cloud/runpod/`
  qualification, `CONTAINER_DISK_GB=150` (vs. the small-model run's
  default 30GB -- this model's weights alone are ~61GB)
- Branch: `main` (same reasoning as the small-model run: no `src/`
  changes to qualify from a feature branch)
- Build: `cargo build --release --features gpu` (~20s -- cuBLAS already
  in the pod image, confirmed by every other GPU qualification in this
  directory)
- Model: `Qwen/Qwen3-30B-A3B`, download **237s** for ~61GB (sharded, 16
  parts) -- RunPod's datacenter bandwidth, not a bottleneck
- Serve: `quern serve --model-dir models/Qwen3-30B-A3B --port 8100 --gpu
  --quantize` -- `--quantize` is **required** here, not optional: the
  server's own log confirmed why --
  `weights quantized to int8 tensors_quantized=18674 tensors_passthrough=193
  before_mb=122128 after_mb=30623` (122GB of BF16 down to 30GB of int8,
  which *does* fit a 24GB card's `GPU weight cache budget
  free_mb=24825 total_mb=25252 budget_mb=19860`, followed immediately by
  `GPU active for matmul (cuBLAS)`). Total `healthy after ~195s` from
  server start -- almost all of that is the int8 quantization pass
  itself, not the GPU load that follows it.
- Tunnel: identical SSH local port-forward as the small-model run, same
  posture (never a public port)

### The one real finding: this model needs `enable_thinking: False`

`Qwen3-30B-A3B` reasons by default (`<think>...</think>` before any
real answer), and neither `lc/langchain_chat.py` nor
`adk/google_adk_chat.py` sets `enable_thinking: False` or raises
`max_tokens` above 60 -- both already-committed scripts, run exactly as
committed against this model, exited 0 having printed nothing but a
half-finished `<think>` block, the entire 60-token budget spent on
reasoning with no room left for an actual answer:

```
<think>
Okay, the user wants me to replace the email in the sentence with [EMAIL]. Let me look at
```

This is **not** a wiring failure -- the request/response round-trip
worked correctly on every single call -- and it is **not** new: this
project's own `lc/langchain_tool_call.py`/`lc/langchain_tool_loop.py`
already set `extra_body={"enable_thinking": False}` for exactly this
reason (issue #54), just never for the two plain-chat scripts, because
every model they'd been run against before this issue was a
non-reasoning family. Once the same override is applied (and
`max_tokens` raised to a more generous 200, matched to a model this
much larger), every path below completed quickly and correctly -- this
is the override used throughout:

```python
extra_body={"enable_thinking": False}
```

### Result

| Path | Framework | What it does | Result | Latency |
|---|---|---|---|---|
| Plain chat | LangChain | `ChatOpenAI.invoke()`, email-redaction prompt | **PASS** -- `"Contact Jane Doe at [EMAIL] for details."` (correctly performed the substitution, unlike every small model tested earlier) | 2.4s |
| Plain chat | ADK | `LlmAgent` + `InMemoryRunner`, same prompt, `get_weather` tool present but unrelated | **PASS** -- same correct answer, tool *not* spuriously called (unlike `Qwen2.5-0.5B-Instruct` earlier) | 9.0s |
| Tool call, one-hop | LangChain | `.bind_tools()`, weather prompt | **PASS** -- `tool_calls: [{'name': 'get_weather', 'args': {'city': 'Paris'}, ...}]` | 18.8s |
| Tool call, full loop | LangChain | tool run locally, result fed back, second request | **PASS** -- `"The weather in Paris is sunny with a temperature of 18°C."` | 38.2s (both requests) |
| Tool call | ADK | `LlmAgent` with `get_weather`, weather prompt, full `InMemoryRunner` loop | **PASS** -- `"The weather in Paris is currently sunny."` | 48.5s |

Exact commands for every row above: `examples/agents/README.md`'s
"Remote, larger model -- `Qwen3-30B-A3B` on GPU" section.

Not run this time (judgment call to bound pod time/cost, not a gap
worth a separate qualification): `adk web`'s interactive UI against
this model -- already demonstrated working against the small models
earlier in this file and in `examples/agents/README.md`'s own "Demo:
`adk web`" section; nothing about the batch results above suggests it
would behave differently.

### Cost

Pod ran ~14 minutes (created 2026-12-28T08:21:36Z, deleted ~08:35:45Z)
at $0.89/hr ≈ **$0.21**, confirmed torn down via `runpodctl pod list` →
`[]` immediately after the last test above completed.
