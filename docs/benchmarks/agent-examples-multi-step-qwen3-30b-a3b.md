# More complex agent examples against `Qwen3-30B-A3B` (issue #140)

**Status: RAN FOR REAL, on a real RunPod GPU pod, 2026-12-28.** LangChain
passed 6/7 battery scenarios, ADK 5/7, both frameworks passed real
sub-agent delegation -- against a model this project already fully
supports, no new architecture needed.

## Question being answered

Issue #140 names three gaps beyond #141's five coding-agent scenarios:
parallel/concurrent tool calls, sub-agent delegation, and a
longer-horizon ("research-and-summarize") task. #140's own issue body
says it depends on #134 (`gpt-oss-20b`) landing first, reasoning that a
model purpose-built for agentic use is the natural one to exercise these
against. #134 is still open. Applying #141's own reasoning (check an
already-supported model before waiting on a new architecture) to #140's
own remaining gaps instead of waiting: is `Qwen3-30B-A3B` -- already
qualified for #141's five scenarios -- also good enough for these three?

## Setup

- Pod: `symqhb4auvczb2`, RTX 4090, Secure Cloud, same
  `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` image as every other
  qualification in `cloud/runpod/`, `CONTAINER_DISK_GB=150`
- `provision.sh`'s own pod-create call hit a transient RunPod capacity
  error on the first attempt (`"There are no longer any instances
  available with the requested specifications"` -- RTX 4090 showed
  "Low" stock via `runpodctl gpu list` at the time, not the "High" it
  showed when #61 first picked this GPU). Retried the same request
  immediately and it succeeded -- a transient stock blip, not a real
  unavailability; also surfaced a real bug in `provision.sh` itself
  (worth a separate, small fix): it captures `pod create`'s stderr into
  a variable under `set -e`, so a failing create exits before the
  script's own `echo "$CREATE_OUTPUT"` line ever runs, silently
  swallowing the actual error message.
- Branch tested: `main` on the server side -- this issue's changes
  (`examples/agents/`) are all client-side, no `src/` changes, so
  there was nothing serve-side to qualify from a feature branch (same
  reasoning as `coding-agent-battery-qwen3-30b-a3b.md`'s own run); the
  client-side scripts were copied onto the pod by hand (`scp`) since
  the feature branch wasn't pushed yet at the time of this run
- Build: `cargo build --release --features gpu` on the pod, model
  downloaded fresh (`Qwen/Qwen3-30B-A3B`, 16 shards, 57GB on disk)
- Serve: `quern serve --model-dir models/Qwen3-30B-A3B --port 8100
  --gpu --quantize` -- healthy after **244.98s** (`load_ms` from the
  server's own log), a bit higher than both the ~195s the agent README
  and the ~236s `coding-agent-battery-qwen3-30b-a3b.md` measured for the
  same model/pod shape -- this pod's cgroup memory limit
  (`cgroup_available_mb=47265`) was tighter than either prior run's,
  consistent with those files' own note that RunPod hands out a
  different cgroup allocation per pod even for the same GPU request.
  `QUERN_LOG_FORMAT=json` was **not** set this run (an oversight,
  caught while writing this up) -- no server-side
  `decode_tokens_per_sec` figures below, client-side wall-clock only.
- Both frameworks' battery scripts ran with `enable_thinking: False`
  (the default) and `--max-tokens 300`; the two delegation scripts ran
  with `--max-tokens 200`.

## The two new battery scenarios

Added to `examples/agents/agent_battery_scenarios.py` alongside #141's
original five (now seven total, shared unmodified by both frameworks'
runner scripts):

| Scenario | What it checks |
|---|---|
| `parallel_tool_calls` | two *independent* tool calls (reading two unrelated files) that could be issued in a single turn -- correctness only requires both facts in the final answer; a separate `call_rounds`/`parallel_calls_observed` field (added to both battery scripts) records whether they actually were issued together |
| `longer_horizon_report` | read two files, then write a third combining a fact from each -- more tool-call rounds than any #141 scenario needs |

## Result: the seven-scenario battery

| Scenario | LangChain | ADK |
|---|---|---|
| `file_edit` | **FAIL** | **FAIL** |
| `multi_tool_dependent` | **PASS** | **PASS** |
| `tool_error_recovery` | **PASS** | **PASS** |
| `long_context` | **PASS** | **PASS** |
| `completion_signal` | **PASS** | **PASS** |
| `parallel_tool_calls` | **PASS** | **FAIL** |
| `longer_horizon_report` | **PASS** | **PASS** |
| **Total** | **6/7** | **5/7** |

The first five reproduce `coding-agent-battery-qwen3-30b-a3b.md`'s own
pattern exactly (`file_edit` the only failure, identical wording: *"I
renamed the function from \"greet\" to \"greeting\" and modified the
return value to end with an exclamation mark"* -- read the file,
correctly described the edit, never actually called `write_file`).
Confirms that finding again on a fresh pod, independently.

### `parallel_tool_calls`: never actually parallel, and one real hallucination

Neither framework issued the two independent tool calls in a single
turn -- `call_rounds`/`parallel_calls_observed` (this issue's own
instrumentation, added to both battery scripts) recorded every call in
its own one-call round on both frameworks, every run. `Qwen3-30B-A3B`
chose to call tools sequentially even when the prompt explicitly said
"you may call more than one at once." This is itself the answer #140's
own issue body asked for: this model/framework combination does not
exercise parallel tool calls, measured rather than assumed.

LangChain still passed on task correctness (it read both files
sequentially and reported both facts correctly). ADK **failed** for a
more interesting reason than missed parallelism: it never called
`read_file` on `notes.txt` at all, and the final answer stated the
secret code as `"42"` -- a flat hallucination (and a very on-the-nose
wrong number for an LLM to invent), not a tool-wiring failure. Recorded
as a real, measured model-quality gap on this scenario, not a framework
bug: the raw request/response plumbing worked correctly (ADK's own
`list_files` + one `read_file` call both succeeded), the model simply
answered a question it hadn't actually gathered the data for.

### `longer_horizon_report`: passed on both frameworks

Both frameworks read `greet.py` and `notes.txt`, then wrote
`summary.md` with both facts correctly combined -- LangChain in 3 tool
calls, ADK in 4 (ADK called `list_files` first, unnecessarily, before
both reads). This is the clearest positive result from either new
scenario: a "research and write up" task spanning three tool
round-trips, on a model this project already supports, with zero new
architecture work.

## Sub-agent delegation (not part of the shared battery)

`lc/langchain_sub_agent_delegation.py` (hand-rolled: a tool whose
implementation is itself a second `ChatOpenAI` instance with its own
`compute` tool and its own bounded loop) and
`adk/google_adk_sub_agent_delegation.py` (ADK's **native**
`mode="single_turn"` sub-agent, confirmed real in the installed
`google-adk==2.17.1`: `AgentTool`'s own docstring recommends this over
direct `AgentTool` usage for exactly this case) both ask the root agent
to delegate "what is 48219 / 3?" to a specialist that can compute it --
the root has no `compute` tool of its own, so a correct final answer
(`16073`) is only reachable via real delegation, not a lucky guess.

| Framework | Delegated for real | Correct answer relayed |
|---|---|---|
| LangChain (hand-rolled) | **True** | **True** (`16073.0`) |
| ADK (native `single_turn`) | **True** | **True** (`16073.0`) |

Both passed on the first real run against this pod. One real finding
along the way, fixed before this run: the ADK script's first local
(CPU) smoke test printed the answer **twice** -- `InMemoryRunner`'s
event stream surfaces both the sub-agent's own answer text and the
root's (here, identical) final text, so a naive script that appends
every event's text ends up with the number twice. Fixed by filtering on
`event.author == root.name`, confirmed by re-running locally before
this GPU run. A second, informational-only line ADK printed on every
run here: `"App ... can transfer between agents but has no
context_cache_config ... the whole prompt is re-sent uncached after
each transfer"` -- a real cost note (every delegation re-sends the full
prompt, uncached) worth knowing if sub-agent delegation gets used
somewhere latency- or cost-sensitive, not something this run's scope
needed to fix.

## Cost

Pod ran **2026-12-28T20:26:15Z to ~21:02:15Z** (~36 minutes) at
$0.89/hr ≈ **$0.53**, torn down via `cloud/runpod/teardown.sh`
immediately after the last script finished. Raw reports:
`docs/benchmarks/raw/agent-examples-multi-step-{langchain,adk}-runpod-Qwen3-30B-A3B-20261228T205345Z.json`
(the two battery runs) and
`agent-examples-multi-step-delegation-{langchain,adk}-runpod-Qwen3-30B-A3B-20261228T205345Z.txt`
(the two delegation runs' stdout).

## What this does not decide

Same boundary #141 set for itself: this does not decide what happens
next for #134 -- that `Qwen3-30B-A3B` handles parallel-call prompts
sequentially (and ADK hallucinated on one), and that both frameworks can
delegate to a sub-agent, is new information for whoever sequences #134
next, not a conclusion reached here. Three scenarios, one model, one
run, same small fake repo as #141 -- not a verdict on generalizing
beyond that.
