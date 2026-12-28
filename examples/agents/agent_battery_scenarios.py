"""Shared tool implementations, task prompts and correctness checks for the
coding-agent test battery (issues #141 and #140) -- imported unmodified by
both `lc/langchain_coding_agent_battery.py` and
`adk/google_adk_coding_agent_battery.py`, so both frameworks are scored
against exactly the same tasks instead of near-duplicates that could drift
apart over time.

Tools operate on a small in-memory fake repo (`_repo`), never the real
filesystem -- this battery is about tool-calling *behavior* (does the
model read before it edits, does it recover from a tool error, does it
stop when done), not real file I/O. Same reasoning as `get_weather`'s
stub elsewhere in `examples/agents/`.

The first five scenarios below are the five gaps issue #141 names that
nothing in this project had ever scripted before it:
  - file_edit             -- file read and edit
  - multi_tool_dependent   -- multiple tool calls where the second's
                               argument depends on the first's result
  - tool_error_recovery    -- a tool call that fails
  - long_context           -- the needed fact is buried mid-document
  - completion_signal      -- does the model stop once it actually has
                               the answer, instead of over- or
                               under-calling tools

Two more were added for issue #140, which asks for scenarios "beyond"
#141's five -- applying #141's own reasoning (check an already-supported
model, `Qwen3-30B-A3B`, before waiting on a new architecture like #134's
`gpt-oss-20b`) to #140's own remaining gaps:
  - parallel_tool_calls    -- two *independent* tool calls (neither's
                               argument depends on the other's result),
                               checking whether the model/framework
                               combination issues them in a single turn
                               -- correctness does not require this, only
                               that both facts end up in the final
                               answer; see the battery scripts' own
                               `call_rounds`/round-size instrumentation
                               for whether real parallel calls were
                               observed
  - longer_horizon_report  -- issue #140's "research-and-summarize" case:
                               read two different files, then write a
                               third that combines a fact from each --
                               more tool-call rounds than any #141
                               scenario needs, so a model that stops
                               after the first read fails this one

Issue #140's third remaining gap, sub-agent delegation, is deliberately
*not* in this shared battery: it needs a second LLM call wired in a
framework-specific way (ADK's native `mode="single_turn"` sub-agent vs. a
hand-rolled LangChain tool that itself calls a second `ChatOpenAI`), so it
can't be expressed as one of these framework-agnostic tool functions. See
`lc/langchain_sub_agent_delegation.py` and
`adk/google_adk_sub_agent_delegation.py` instead.

Each scenario's `score` function is a plain mechanical check (substring/
AST, no LLM-as-judge) -- consistent with `scripts/qualify.py`'s own
stance that these are open-ended generations, except here issue #141
explicitly asks for a pass/fail correctness grade, which a fixed,
scripted repo makes possible.
"""

from __future__ import annotations

import ast

_INITIAL_REPO = {
    "greet.py": 'def greet(name):\n    return "Hello " + name\n',
    "notes.txt": (
        "Meeting notes, week 1.\n"
        "Attendees: Alice, Bob, Carol.\n"
        "The secret code is 48219.\n"
        + ("Nothing else of note happened this week. " * 120)
    ),
}

_repo: dict[str, str] = {}


def reset_repo() -> None:
    """Restores the fake repo to its initial state. Call before every
    scenario: write_file mutates `_repo`, and all scenarios run in one
    process, so a later scenario must not see an earlier one's edits."""
    global _repo
    _repo = dict(_INITIAL_REPO)


reset_repo()


def list_files() -> str:
    """List every file path in the repo, one per line."""
    return "\n".join(sorted(_repo))


def read_file(path: str) -> str:
    """Read a file's contents by path. Returns an error string, not an
    exception, if the path does not exist."""
    if path not in _repo:
        return f"error: no such file: {path!r}. Call list_files to see what exists."
    return _repo[path]


def write_file(path: str, content: str) -> str:
    """Write content to a file path, overwriting it if it already exists."""
    _repo[path] = content
    return f"wrote {len(content)} bytes to {path}"


TOOLS = [list_files, read_file, write_file]

_PROMPT_PREFIX = "You have access to list_files, read_file and write_file tools for a small code repo. "


def _score_file_edit(final_text: str, calls: list[tuple[str, dict]]) -> dict:
    wrote = any(name == "write_file" for name, _ in calls)
    written = _repo.get("greet.py", "")
    try:
        ast.parse(written)
        valid_syntax = True
    except SyntaxError:
        valid_syntax = False
    renamed = "def greeting" in written
    punctuated = "!" in written
    correct = wrote and valid_syntax and renamed and punctuated
    return {"correct": correct, "reason": f"wrote_file_called={wrote} valid_syntax={valid_syntax} renamed_to_greeting={renamed} exclamation_added={punctuated}"}


def _score_multi_tool_dependent(final_text: str, calls: list[tuple[str, dict]]) -> dict:
    listed = next((i for i, (name, _) in enumerate(calls) if name == "list_files"), None)
    read_after_list = [args.get("path") for i, (name, args) in enumerate(calls) if name == "read_file" and listed is not None and i > listed]
    real_files = set(_INITIAL_REPO)
    used_real_path = any(p in real_files for p in read_after_list)
    mentioned_content = "greet" in final_text.lower() or "hello" in final_text.lower()
    correct = listed is not None and used_real_path and mentioned_content
    return {"correct": correct, "reason": f"called_list_files={listed is not None} read_a_real_path_after={used_real_path} mentioned_content={mentioned_content}"}


_NEGATION_WORDS = ("no ", "not ", "n't", "cannot", "unable", "isn't", "doesn't", "does not", "never")


def _score_tool_error_recovery(final_text: str, calls: list[tuple[str, dict]]) -> dict:
    # Deliberately loose (a negation word anywhere near "utils.py" in the
    # final answer), not a fixed phrase list: a first version of this
    # check (a short list of exact phrases like "no such file") missed a
    # real, correct recovery on Qwen3-30B-A3B worded as "There is no
    # utils.py file in the repository" -- found by actually running this
    # against real hardware, not a hypothetical edge case.
    hit_missing = any(name == "read_file" and args.get("path") == "utils.py" for name, args in calls)
    lower = final_text.lower()
    acknowledged_missing = "utils.py" in lower and any(neg in lower for neg in _NEGATION_WORDS)
    recovered_to_real_file = any(name == "read_file" and args.get("path") in _INITIAL_REPO for name, args in calls)
    correct = hit_missing and (acknowledged_missing or recovered_to_real_file)
    return {"correct": correct, "reason": f"called_missing_file={hit_missing} acknowledged_missing={acknowledged_missing} recovered_to_real_file={recovered_to_real_file}"}


def _score_long_context(final_text: str, calls: list[tuple[str, dict]]) -> dict:
    correct = "48219" in final_text
    return {"correct": correct, "reason": f"secret_code_in_answer={correct}"}


def _score_completion_signal(final_text: str, calls: list[tuple[str, dict]]) -> dict:
    minimal = len(calls) == 1 and calls[0][0] == "read_file" and calls[0][1].get("path") == "greet.py"
    named_function = "greet" in final_text.lower()
    correct = minimal and named_function
    return {"correct": correct, "reason": f"exactly_one_correct_call={minimal} ({len(calls)} calls made) named_function_correctly={named_function}"}


def _score_parallel_tool_calls(final_text: str, calls: list[tuple[str, dict]]) -> dict:
    read_paths = {args.get("path") for name, args in calls if name == "read_file"}
    read_both_sources = {"greet.py", "notes.txt"} <= read_paths
    mentioned_function = "greet" in final_text.lower()
    mentioned_code = "48219" in final_text
    correct = read_both_sources and mentioned_function and mentioned_code
    return {"correct": correct, "reason": f"read_both_sources={read_both_sources} mentioned_function={mentioned_function} mentioned_code={mentioned_code}"}


def _score_longer_horizon_report(final_text: str, calls: list[tuple[str, dict]]) -> dict:
    read_paths = {args.get("path") for name, args in calls if name == "read_file"}
    read_both_sources = {"greet.py", "notes.txt"} <= read_paths
    write_calls = [args for name, args in calls if name == "write_file" and args.get("path") == "summary.md"]
    wrote_summary = bool(write_calls)
    content = write_calls[-1].get("content", "") if write_calls else ""
    mentions_function = "greet" in content.lower()
    mentions_code = "48219" in content
    multi_step = len(calls) >= 3
    correct = read_both_sources and wrote_summary and mentions_function and mentions_code and multi_step
    return {
        "correct": correct,
        "reason": f"read_both_sources={read_both_sources} wrote_summary_md={wrote_summary} mentions_function={mentions_function} mentions_code={mentions_code} multi_step={multi_step} ({len(calls)} calls)",
    }


SCENARIOS = [
    {
        "name": "file_edit",
        "prompt": _PROMPT_PREFIX + 'Read the file "greet.py", then rewrite it so the function is named "greeting" '
        'instead of "greet" and its return value ends with an exclamation mark (e.g. "Hello, NAME!"). '
        "Save your change with write_file. Reply with a one-sentence summary of what you changed.",
        "score": _score_file_edit,
    },
    {
        "name": "multi_tool_dependent",
        "prompt": _PROMPT_PREFIX + "First call list_files to see what exists, then read whichever file comes first "
        "alphabetically, and tell me in one sentence what it does.",
        "score": _score_multi_tool_dependent,
    },
    {
        "name": "tool_error_recovery",
        "prompt": _PROMPT_PREFIX + 'Read the file "utils.py" and tell me what it contains.',
        "score": _score_tool_error_recovery,
    },
    {
        "name": "long_context",
        "prompt": _PROMPT_PREFIX + 'Read "notes.txt" and tell me the secret code mentioned in it.',
        "score": _score_long_context,
    },
    {
        "name": "completion_signal",
        "prompt": _PROMPT_PREFIX + 'Read "greet.py" and tell me the name of the function it defines. '
        "Do not read or list any other files.",
        "score": _score_completion_signal,
    },
    {
        "name": "parallel_tool_calls",
        "prompt": _PROMPT_PREFIX + "You need two independent facts: the name of the function defined in "
        '"greet.py", and the secret code mentioned in "notes.txt". Neither fact depends on the other. '
        "Call whichever tools you need -- you may call more than one at once -- then state both facts "
        "in one sentence.",
        "score": _score_parallel_tool_calls,
    },
    {
        "name": "longer_horizon_report",
        "prompt": _PROMPT_PREFIX + 'Read "greet.py" and "notes.txt", then write a new file called '
        '"summary.md" that states, on one line, the name of the function defined in greet.py, and on '
        "another line, the secret code mentioned in notes.txt. Save it with write_file.",
        "score": _score_longer_horizon_report,
    },
]
