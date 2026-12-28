"""Shared tool implementations, task prompts and correctness checks for the
coding-agent test battery (issue #141) -- imported unmodified by both
`lc/langchain_coding_agent_battery.py` and
`adk/google_adk_coding_agent_battery.py`, so both frameworks are scored
against exactly the same five tasks instead of near-duplicates that could
drift apart over time.

Tools operate on a small in-memory fake repo (`_repo`), never the real
filesystem -- this battery is about tool-calling *behavior* (does the
model read before it edits, does it recover from a tool error, does it
stop when done), not real file I/O. Same reasoning as `get_weather`'s
stub elsewhere in `examples/agents/`.

The five scenarios below are the five gaps issue #141 names that nothing
in this project had ever scripted before it:
  - file_edit             -- file read and edit
  - multi_tool_dependent   -- multiple tool calls where the second's
                               argument depends on the first's result
  - tool_error_recovery    -- a tool call that fails
  - long_context           -- the needed fact is buried mid-document
  - completion_signal      -- does the model stop once it actually has
                               the answer, instead of over- or
                               under-calling tools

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
]
