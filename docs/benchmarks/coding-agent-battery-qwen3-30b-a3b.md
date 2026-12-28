# Coding-agent test battery against `Qwen3-30B-A3B` (issue #141)

**Status: RAN FOR REAL, on a real RunPod GPU pod, 2026-12-28.**
4/5 scenarios passed on both LangChain and ADK (identical pattern on
both frameworks), against a model this project already fully supports
-- no new architecture work needed.

## Question being answered

Issue #141, a prerequisite inserted ahead of #134 (a brand-new
architecture, `gpt-oss-20b`, specifically to help coding/dev agents):
before investing in that, is a model this project *already* supports
well (`Qwen3-30B-A3B` -- real weights, `--gpu` decode measured,
`qualify.py`'s general quality battery already passed, see #86/#116/
#111) actually good at being a coding/dev agent? Every example/test run
against real hardware before this issue checked only generic quality or
a single tool-call hop (`docs/benchmarks/agent-remote-qualification.md`)
-- none of it was coding-agent-shaped: file read+edit, multi-step tool
chains with a dependent argument, tool-call errors, long context, or
whether the model recognizes when it's actually done.

## Setup

- Pod: `yj9myn53e4ihqd`, RTX 4090, Secure Cloud, same
  `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` image as every other
  qualification in `cloud/runpod/`, `CONTAINER_DISK_GB=150` (same as the
  `Qwen3-30B-A3B` run in `agent-remote-qualification.md` -- the model
  weights alone are ~61GB)
- Branch tested: `main` on the server side -- this issue's changes
  (`examples/agents/`, `scripts/qualify.py`) are all client-side, no
  `src/` changes, so there was nothing serve-side to qualify from a
  feature branch (same reasoning as `agent-remote-qualification.md`'s
  own `Qwen3-30B-A3B` run)
- Build: `cargo build --release --features gpu` -- **23.12s**, confirmed
  via cargo's own `Finished` log line (cuBLAS already in the pod image)
- Model: `Qwen/Qwen3-30B-A3B`, downloaded fresh on the pod (sharded, 16
  parts, ~61GB)
- Serve: `QUERN_LOG_FORMAT=json quern serve --model-dir
  models/Qwen3-30B-A3B --port 8100 --gpu --quantize` -- `--quantize`
  required, same reasoning as the prior qualification (122GB BF16 does
  not fit a 24GB card). Healthy after **236s** from server start (int8
  quantization + GPU weight-cache load; a bit higher than the ~195s the
  prior qualification measured for the same model/pod shape, not
  investigated further -- consistent with that file's own point that
  this pass is mostly the quantization step, not the GPU load itself)
- `QUERN_LOG_FORMAT=json` was forced on the server for issue #130's
  technique (below); client scripts ran on this dev machine against the
  pod over the same SSH local port-forward posture as every other
  qualification here (never a public port)
- Both frameworks' battery scripts were run with `enable_thinking:
  False` (their own default -- see `examples/agents/README.md`'s "only
  once `enable_thinking: False` is set" for why that matters on this
  model family) and the default `--max-tokens 300`

## The five scenarios

Defined once in `examples/agents/agent_battery_scenarios.py`, shared
unmodified by both frameworks' runner scripts -- see that file or
`examples/agents/README.md`'s "Coding-agent test battery" section for
the exact prompts and mechanical (non-LLM-judged) correctness checks.

| Scenario | What it checks |
|---|---|
| `file_edit` | read a file, edit it, save the edit with `write_file` |
| `multi_tool_dependent` | a second tool call's argument depends on the first's result |
| `tool_error_recovery` | a tool call that fails (reading a nonexistent file) |
| `long_context` | the fact asked about is buried mid-document, not near the end |
| `completion_signal` | does the model stop once it actually has the answer |

## Result

| Scenario | LangChain | ADK | Requests/tool calls |
|---|---|---|---|
| `file_edit` | **FAIL** | **FAIL** | 2 / 1 |
| `multi_tool_dependent` | **PASS** | **PASS** | 3 / 2 |
| `tool_error_recovery` | **PASS** | **PASS** | 3 / 2 |
| `long_context` | **PASS** | **PASS** | 2 / 1 |
| `completion_signal` | **PASS** | **PASS** | 2 / 1 |
| **Total** | **4/5** | **4/5** | |

Both frameworks produced the *identical* pass/fail pattern, and on
`file_edit` the identical final answer, word for word:
`"I renamed the function from \"greet\" to \"greeting\" and modified the
return value to end with an exclamation mark."` -- strong evidence this
is a real model behavior, not noise from either framework's own
plumbing.

### The one real model-quality gap: `file_edit`

`Qwen3-30B-A3B` read `greet.py`, correctly *described* the exact edit
asked for in prose, and then simply never called `write_file` to
persist it -- on both frameworks, independently, with the same wording.
This is the clearest answer issue #141 asked for: a real, measured limit
of this already-supported model on a genuine coding-agent "make the
edit, not just describe it" task, not a wiring problem. Whether
`gpt-oss-20b` (#134) or another model does better at the write-back
step is now a concrete, informative question instead of a hypothetical
one.

### A real harness bug found and fixed while running this (not hypothetical)

`tool_error_recovery`'s first LangChain run (against this same pod)
scored a **false FAIL**: the model's real answer --
`"The files in the repository are: \`greet.py\`, \`notes.txt\`. There is
no \`utils.py\` file in the repository. Let me know if you'd like to
read the contents of any of the existing files."` -- is a correct
recovery (it listed real files and clearly said the requested one
doesn't exist), but `agent_battery_scenarios.py`'s first version checked
a short list of exact phrases (`"no such file"`, `"doesn't exist"`,
etc.) that didn't happen to match this exact wording. Fixed to a looser
check (any negation word near `"utils.py"` in the final answer) and
re-run against the same pod -- `tool_error_recovery` now correctly
scores **PASS** on both frameworks. Recorded here the same way
`agent-remote-qualification.md` records its own two real bugs: found by
actually running this against real hardware, not by reading the code.

### Latency: real server-side numbers, from issue #130's own fix

The LangChain script's `--quern-log` option (issue #130's technique,
applied here for the first time outside `scripts/qualify.py` itself)
matched every real HTTP request to `quern serve`'s own
`decode_tokens_per_sec`/`prefill_tokens_per_sec`, computed server-side,
not inferred from client wall time. Representative figures across all
11 LangChain requests: `decode_tokens_per_sec` ranged **4.6-6.96**,
`prefill_tokens_per_sec` **27.3-69.45** -- consistent with the
sub-10-tok/s decode this hardware class already measured for this model
in `qwen3-moe-qualification.md`'s "Caution on speed" section, now a real
per-request figure instead of an inferred one.

The clearest single data point: `long_context`'s second request (the
1320-token prefill carrying the buried-fact document) measured
`decode_tokens_per_sec: 2.44` -- well below every other request's
4.6-6.96 range, on the same server, same model, same pod, no other
variable changed except the much longer context. Exactly the kind of
number issue #130 existed to make visible instead of throwing away.

No equivalent server-side figure for ADK: `InMemoryRunner` loops
requests internally with no documented 1:1 event-to-request boundary
this battery could match against quern's log by order (the technique
that works for LangChain specifically because every request there is
this script's own explicit `llm.invoke()` call) -- see
`examples/agents/google_adk_coding_agent_battery.py`'s own comment.
Client-side wall-clock elapsed time per scenario was comparable between
frameworks (within a few seconds on every scenario but
`tool_error_recovery`, where ADK's extra tool-call round trip added
~8s) -- not a throughput comparison, since neither framework's
client-side number isolates decode from prefill/HTTP overhead the way
the LangChain script's server-matched figures do.

## Cost

Pod ran **2026-12-28T19:34:38Z to ~19:55:37Z** (~21 minutes) at
$0.89/hr ≈ **$0.31**, confirmed torn down via `runpodctl pod list` →
`[]` immediately after the last ADK scenario completed. Raw logs:
`docs/benchmarks/raw/coding-agent-battery-runpod-Qwen3-30B-A3B-20261228T195617Z.log`
(server's own `QUERN_LOG_FORMAT=json` log) and the two frameworks' full
JSON reports in the same directory.

## What this does not decide

Same boundary issue #141 itself set: this does not decide what happens
next for #134 -- that `file_edit`'s write-back step is the one gap found
here is new information for whoever sequences #134 next, not a
conclusion reached by this qualification. It also doesn't reach a
verdict on `multi_tool_dependent`/`tool_error_recovery`/`long_context`/
`completion_signal` generalizing beyond this one model and this one
small fake repo -- five scenarios, one model, one run.
