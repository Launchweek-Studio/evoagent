"""context.py: the first user message never leaks hidden tests or other programs' scores."""
from __future__ import annotations

import json

import pytest

from evoagent.agent.context import SYSTEM_PROMPT, build_context
from evoagent.config import RunnerSpec, TaskSpec
from evoagent.db import ProgramDB
from evoagent.models import Candidate, EvalResult, Job, Mode, Program


def prog(pid: str, score: float, notes: dict, mode: str = "refine", hot_file: str | None = None) -> Program:
    return Program(id=pid, parent_ids=[], mode=mode, status="scored", search_score=score,
                   notes=json.dumps(notes), hot_file=hot_file, commit_sha="0" * 40,
                   trajectory_path=f"traj/{pid}.jsonl")


@pytest.fixture
def task(tmp_path):
    hidden = tmp_path / "hidden_store"
    (hidden / "search").mkdir(parents=True)
    (hidden / "search" / "test_secret_tie_break.py").write_text("def test_x(): ...\n")
    return TaskSpec(
        name="t", repo=tmp_path, goal="Make words() drop punctuation.", visible_tests_dir=tmp_path / "vis",
        hidden_dir=hidden, protected_globs=["tests/**"],
        runner=RunnerSpec(visible="python -m pytest -q /visible_tests",
                          regression="python -m pytest -q tests",
                          search="pytest -c /eval/pytest.ini --junitxml /eval/out/search.xml /eval/search",
                          holdout="pytest -c /eval/pytest.ini --junitxml /eval/out/holdout.xml /eval/holdout"))


@pytest.mark.parametrize("mode", ["draft", "refine", "rewrite", "crossover"])
def test_context_has_parent_info_and_no_hidden_paths_or_other_scores(task, mode):
    a = prog("parA", 0.5123, {"tried": "regex split", "observed": "2 of 3 pass", "why": "w", "next": "n"},
             hot_file="textstats/core.py")
    b = prog("parB", 0.4321, {"tried": "str.translate", "observed": "o", "why": "w", "next": "n"})
    leader = prog("lead", 0.9876, {"tried": "leader approach", "observed": "o", "why": "w", "next": "n"})
    parents = {"draft": [], "refine": [a], "rewrite": [a], "crossover": [a, b]}[mode]
    ctx = build_context(task=task, mode=mode, parents=parents, hot_file=a.hot_file if mode == "rewrite" else None,
                        crossover_diffs=["+fix A", "+fix B"] if mode == "crossover" else (),
                        regression_failures=["tests/test_regression.py::test_top_words_plain"] if parents else (),
                        population=[leader, a])

    for secret in (str(task.hidden_dir), "hidden_store", "test_secret_tie_break", "/eval", "holdout",
                   task.runner.search, task.runner.holdout, task.runner.regression, "0.9876", "0.988"):
        assert secret not in ctx and secret not in SYSTEM_PROMPT
    assert "Make words() drop punctuation." in ctx and "leader approach" in ctx
    for p in parents:
        assert f"{p.search_score:.4f}" in ctx
    if parents:
        assert "regex split" in ctx and "tests/test_regression.py::test_top_words_plain" in ctx
    if mode == "rewrite":
        assert "Rewrite textstats/core.py" in ctx
    if mode == "crossover":
        assert "/parents/parB" in ctx and "+fix A" in ctx and "+fix B" in ctx


def test_workers_are_told_what_is_missing_when_their_code_is_graded():
    assert "/visible_tests, /parents and files you create outside /work are not there when it is graded" in SYSTEM_PROMPT


def test_regression_failures_come_from_the_latest_rejected_child(tmp_path):
    db = ProgramDB(tmp_path / "run.db")

    def store(job_id, pid, status, score, rows, parents=()):
        job = Job(job_id, Mode.REFINE if parents else Mode.DRAFT, list(parents))
        db.job_started(job, 0)
        db.record(job, Candidate(id=pid, workspace="", commit_sha="0" * 40, trajectory_path=""),
                  EvalResult(status, score, test_results=rows))

    store(1, "p", "scored", 0.5, [("regression", "r1", "pass"), ("regression", "r2", "pass")])
    parent = db.scored_programs()[0]
    store(2, "c1", "rejected", None, [("regression", "r1", "fail"), ("regression", "r2", "pass")], [parent])
    store(3, "c2", "rejected", None, [("regression", "r2", "error"), ("regression", "r1", "pass")], [parent])
    assert db.regression_failures("p") == ["r2"]
    assert db.regression_failures("nobody") == []
    # A gate that only reports visible_failures still reaches the next agent's context.
    job = Job(4, Mode.REFINE, [parent])
    db.job_started(job, 0)
    db.record(job, Candidate(id="c3", workspace="", commit_sha="0" * 40, trajectory_path=""),
              EvalResult("rejected", reason="regression", visible_failures=["tests/t.py::test_a"]))
    assert db.regression_failures("p") == ["tests/t.py::test_a"]
