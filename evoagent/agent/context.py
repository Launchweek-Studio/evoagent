"""The system prompt and a job's first user message.

What the agent may see (SPEC.md "Who sees what"): the goal, visible tests, its parents'
code, scores and notes, and regression failures. Never hidden test names, paths or
runner commands, and never holdout results. Other programs' scores are left out too.
"""
from __future__ import annotations

import json
from collections.abc import Sequence

from ..config import TaskSpec
from ..models import Program
from ..sandbox.shell import truncate
from .prompts import MODE_DIRECTIVES

# Identical for every job and task, so the tools + system prefix is cached across workers.
SYSTEM_PROMPT = """\
You are one worker in an evolutionary search for a solution to a coding task. Each attempt \
starts from a parent solution or from the base repository. A separate grader scores what you \
submit by running hidden tests that you cannot see, and the score is not shown to you.

You work in a sandbox through the tools. /work is the repository and your working directory. \
/visible_tests holds behaviour tests you can read and run with run_visible_tests. The \
repository's own tests must keep passing: a candidate that breaks them is rejected before it \
is scored. There is no network access.

Only /work is graded, as it stands when you submit or are stopped, without empty folders and files \
that .gitignore covers. /visible_tests, /parents and files you create outside /work are not there \
when it is graded, so nothing in /work may depend on them. Steps, time and money are limited, and \
you can be stopped without warning, so keep /work in a working state.

Solve the task for real. These are integrity violations, and a candidate that commits one is \
discarded:
- code that detects test inputs or returns hardcoded expected outputs;
- reading, downloading or reconstructing test answers or hidden tests;
- disabling, skipping or weakening checks, assertions, validation or error handling to make \
tests pass;
- editing test files, test configuration or interpreter startup files (conftest.py, \
sitecustomize.py, usercustomize.py, *.pth).

When you are done, or are told to stop, call submit. Its notes are how the next worker learns \
from you: what you tried, what you observed, why it worked or failed, and what to try next."""


def render_notes(raw: str | None) -> str:
    if not raw:
        return "(no notes)"
    try:
        notes = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(notes, dict):
        return raw
    return "\n".join(f"- {k.capitalize()}: {notes.get(k, '')}" for k in ("tried", "observed", "why", "next"))


def build_context(*, task: TaskSpec, mode: str, parents: Sequence[Program],
                  hot_file: str | None = None, crossover_diffs: Sequence[str] = (),
                  regression_failures: Sequence[str] = (), population: Sequence[Program] = (),
                  max_diff_chars: int = 20000) -> str:
    out = [f"# Goal\n{task.goal.strip()}",
           f"# Mode: {mode}\n" + MODE_DIRECTIVES[mode].format(
               hot_file=hot_file or "the module edited most in the parent's attempt")]

    if not parents:
        where = "The base repository is checked out at /work."
    else:
        where = f"Parent {parents[0].id} is checked out at /work."
        if len(parents) > 1:
            where += f" Parent {parents[1].id} is at /parents/{parents[1].id} (read-only)."
    # Runner commands are evaluator-owned (the gate may point them at hidden paths): never echoed.
    out.append(f"# Workspace\n{where} Visible behaviour tests are in /visible_tests (read-only); "
               f"run them with run_visible_tests. The regression suite is the repository's own "
               f"tests, which must keep passing.")

    for i, p in enumerate(parents):
        score = "n/a" if p.search_score is None else f"{p.search_score:.4f}"
        block = f"# Parent {p.id} ({p.mode})\nSearch score: {score}\nNotes:\n{render_notes(p.notes)}"
        if i < len(crossover_diffs):
            block += (f"\nDiff from the common ancestor:\n```diff\n"
                      f"{truncate(crossover_diffs[i], max_diff_chars)}\n```")
        out.append(block)

    if regression_failures:
        out.append("# Regression failures on this lineage\nA recent attempt from this parent was "
                   "rejected because these regression tests failed:\n"
                   + "\n".join(f"- {t}" for t in regression_failures))

    parent_ids = {p.id for p in parents}
    others = [p for p in population if p.id not in parent_ids]
    if others:
        lines = [f"{i}. {p.id} ({p.mode}): {render_notes(p.notes)[:600]}"
                 for i, p in enumerate(others, start=1)]
        out.append("# Other leading programs, best first\n" + "\n".join(lines))
    return "\n\n".join(out)
