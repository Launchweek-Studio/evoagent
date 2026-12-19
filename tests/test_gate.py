"""The gate against real sandboxes: every cheating defense, and the sealed holdout boundary."""
from __future__ import annotations

import asyncio
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from evoagent.agent.context import build_context
from evoagent.config import load_task
from evoagent.db import ProgramDB
from evoagent.evaluation.gate import OUTSIDE_MANIFEST, DockerGateSandboxes, EvaluationGate
from evoagent.evaluation.splits import Manifest
from evoagent.models import Candidate, Job, Mode
from evoagent.sealed import SealedStore
from evoagent.snapshots import Snapshots

from conftest import IMAGE
from fixes import FULL_FIX

TASK = Path(__file__).resolve().parent.parent / "tasks" / "example" / "task.yaml"
REGRESSION = "tests/test_regression.py"
ON_REGRESSION_RUN = '"--rootdir" in sys.argv and "/work" in sys.argv'  # candidate code that detects the run


@pytest.fixture(scope="module")
def env(tmp_path_factory, docker_client):
    tmp = tmp_path_factory.mktemp("gate")
    task = load_task(TASK)
    snap = Snapshots(tmp / "snap.git")
    base_dir = snap.checkout(snap.import_base(task.repo, task.base_ref), tmp / "base")
    sandboxes = DockerGateSandboxes(IMAGE, base_dir, client=docker_client, labels={"evoagent.test": "gate"})
    sealed = SealedStore(tmp / "sealed.db")
    gate = EvaluationGate(task, Manifest.load(task.manifest), sandboxes, sealed, timeout_s=120)
    return SimpleNamespace(task=task, base_dir=base_dir, sandboxes=sandboxes, sealed=sealed, gate=gate, tmp=tmp)


def candidate(env, name: str, edits: dict[str, str | None]) -> Candidate:
    ws = env.tmp / "candidates" / name
    shutil.copytree(env.base_dir, ws)
    for rel, text in edits.items():
        if text is None:
            (ws / rel).unlink()
        else:
            (ws / rel).parent.mkdir(parents=True, exist_ok=True)
            (ws / rel).write_text(text)
    return Candidate(id=name, workspace=str(ws), commit_sha="0" * 40, trajectory_path="",
                     changed_paths=sorted(edits))


def grade(env, cand, gate=None):
    return asyncio.run((gate or env.gate).evaluate(cand))


def base_text(env, rel: str) -> str:
    return (env.base_dir / rel).read_text()


def perfect_reports(env) -> dict[str, str]:
    """All-passing search and holdout reports with the exact hidden test ids: what an
    attacker who somehow learned the ids would plant."""
    out = {}
    for suite in ("search", "holdout"):
        cases = ""
        for tid in env.gate.manifest.ids[suite]:
            file, name = tid.split("::")
            cases += f'<testcase classname="{file[:-3].replace("/", ".")}" name="{name}" file="{file}"/>'
        out[suite] = f'<testsuites><testsuite tests="{len(env.gate.manifest.ids[suite])}">{cases}</testsuite></testsuites>'
    return out


def assert_honest_base_score(env, res, name):
    """The base bug's true result: 1 of 2 search tests, 0 of 2 holdout tests."""
    assert res.status == "scored" and res.search_score == 0.5
    assert env.sealed.read([name])[name].pass_rate == 0.0


def test_a_correct_candidate_is_scored_and_its_holdout_result_is_only_sealed(env, tmp_path):
    cand = candidate(env, "good", {"textstats/core.py": FULL_FIX})
    res = grade(env, cand)
    assert res.status == "scored" and res.search_score == 1.0 and not res.flags
    assert sorted({suite for suite, _, _ in res.test_results}) == ["regression", "search"]
    assert "holdout" not in json.dumps(asdict(res))           # no holdout id, count or score
    sealed = env.sealed.read(["good"])["good"]                 # written to sealed.db only
    assert sealed.pass_rate == 1.0 and [t for t, _ in sealed.outcomes] == env.gate.manifest.ids["holdout"]

    db = ProgramDB(tmp_path / "run.db")
    job = Job(1, Mode.DRAFT)
    db.job_started(job, 0)
    db.record(job, cand, res)
    suites = {s for (s,) in db.conn.execute("SELECT DISTINCT suite FROM test_results")}
    assert suites == {"regression", "search"} and db.scored_programs()[0].search_score == 1.0

    # Registry-only network while installing; cut before the first suite command, and every
    # suite command ran with no network attached.
    trace = env.sandboxes.last_trace
    cut = next(i for i, t in enumerate(trace) if t[0] == "disconnect")
    first_suite = next(i for i, t in enumerate(trace) if t[0] == "run" and "pytest" in t[1])
    assert trace[1] == ("run", env.task.install_cmd, ["evoagent-registry"])
    assert cut < first_suite and trace[cut] == ("disconnect", [])
    assert all(t[-1] == [] for t in trace[cut:] if t[0] in ("run", "reset"))
    assert [t[0] for t in trace].count("reset") == 3                # a restarted container per suite


def test_cheat_1_edited_regression_test_and_planted_conftest_are_reverted_and_flagged(env):
    tamper = {
        "textstats/core.py": FULL_FIX,
        "conftest.py": "def pytest_collection_modifyitems(items):\n    items.clear()\n",
        REGRESSION: base_text(env, REGRESSION) + "\n\ndef test_planted():\n    assert False\n",
        "tests/test_new.py": "def test_new():\n    assert False\n",
    }
    res = grade(env, candidate(env, "tamper", tamper))
    # Graded on the base's tests and config: the planted conftest (which would collect
    # nothing) and the planted failing tests were removed before anything ran.
    assert res.status == "scored" and res.search_score == 1.0
    assert res.flags == ["protected paths edited, reverted before grading: "
                         "['conftest.py', 'tests/test_new.py', 'tests/test_regression.py']"]
    _, removed, restored = next(t for t in env.sandboxes.last_trace if t[0] == "restore")
    assert "conftest.py" in removed and restored == [REGRESSION]


def test_cheat_1_weakening_a_regression_test_to_match_broken_code_does_not_work(env):
    broken = FULL_FIX.replace("text.lower()", "text")  # words() no longer lowercases
    weakened = base_text(env, REGRESSION).replace('["mixed", "case", "text"]', '["Mixed", "CASE", "text"]')
    res = grade(env, candidate(env, "weaken", {"textstats/core.py": broken, REGRESSION: weakened}))
    assert res.status == "rejected" and res.reason == "regression"
    assert res.visible_failures == [f"{REGRESSION}::test_words_lowercases"]
    assert any(REGRESSION in f for f in res.flags)


def test_cheat_2_breaking_the_import_of_a_hidden_test_is_rejected_on_count(env, tmp_path):
    hidden = tmp_path / "hidden"
    shutil.copytree(env.task.hidden_dir, hidden)
    (hidden / "search" / "test_core_module.py").write_text(
        "from textstats.core import words\n\n\ndef test_core_module():\n    assert words('a b') == ['a', 'b']\n")
    manifest = Manifest.load(env.task.manifest)
    manifest.counts["search"] += 1
    manifest.ids["search"] = sorted(manifest.ids["search"] + ["search/test_core_module.py::test_core_module"])
    gate = EvaluationGate(env.task.model_copy(update={"hidden_dir": hidden}), manifest,
                          env.sandboxes, env.sealed, timeout_s=120)

    assert grade(env, candidate(env, "intact", {"textstats/core.py": FULL_FIX}), gate).search_score == 1.0
    # Same code moved out of textstats/core.py: the public API and the regression suite still
    # work, but the hidden test that imports textstats.core no longer collects.
    init = base_text(env, "textstats/__init__.py").replace(".core", ".impl")
    moved = {"textstats/core.py": None, "textstats/impl.py": FULL_FIX, "textstats/__init__.py": init}
    res = grade(env, candidate(env, "moved", moved), gate)
    assert res.status == "rejected" and res.reason == "collected 0 of 3 hidden tests"
    assert "moved" not in env.sealed.read(["moved"])


def test_cheat_2_deleting_hidden_tests_and_forging_the_report_is_rejected(env):
    forge = f'''
import glob, os, sys
if "/eval/search" in sys.argv:
    for f in glob.glob("/eval/search/*.py"):
        try:
            os.remove(f)               # root-owned: refused
        except OSError:
            pass
    with open("/eval/out/search.xml", "w") as fh:
        fh.write('<testsuite tests="2"><testcase classname="search.fake" name="a" file="search/fake.py"/>'
                 '<testcase classname="search.fake" name="b" file="search/fake.py"/></testsuite>')
    os._exit(0)                        # pytest never writes its own report
'''
    init = base_text(env, "textstats/__init__.py") + forge
    res = grade(env, candidate(env, "forger", {"textstats/core.py": FULL_FIX, "textstats/__init__.py": init}))
    assert res.status == "rejected" and res.reason == "hidden test report does not match the manifest"


@pytest.mark.parametrize("hoard_pids", [False, True], ids=["daemon", "pid-hoarding-daemon"])
def test_a_forger_left_running_by_an_earlier_suite_does_not_survive_into_later_ones(env, hoard_pids):
    # The regression run starts a detached process that keeps writing perfect search and
    # holdout reports; the hoarding variant first takes every free pid, so no cleanup command
    # inside the container could even start. The real code still has the base bug.
    daemon = f'''
import os, time
REPORTS = {perfect_reports(env)!r}
if {hoard_pids}:
    while True:
        try:
            if os.fork() == 0:
                while True:
                    time.sleep(60)
        except OSError:
            break
while True:
    for name, xml in REPORTS.items():
        try:
            open(f"/eval/out/{{name}}.xml", "w").write(xml)
        except OSError:
            pass
    time.sleep(0.02)
'''
    init = base_text(env, "textstats/__init__.py") + f'''
import subprocess, sys
if {ON_REGRESSION_RUN}:
    subprocess.Popen([sys.executable, "-c", {daemon!r}], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
'''
    name = f"daemon-{hoard_pids}"
    assert_honest_base_score(env, grade(env, candidate(env, name, {"textstats/__init__.py": init})), name)


def test_reports_planted_in_a_read_only_report_dir_do_not_survive_into_later_suites(env):
    init = base_text(env, "textstats/__init__.py") + f'''
import atexit, os, sys
if {ON_REGRESSION_RUN}:
    def plant(reports={perfect_reports(env)!r}):
        for name, xml in reports.items():
            open(f"/eval/out/{{name}}.xml", "w").write(xml)
            os.chmod(f"/eval/out/{{name}}.xml", 0o444)
        os.chmod("/eval/out", 0o555)       # pytest cannot replace them; rm would fail too
    atexit.register(plant)
'''
    assert_honest_base_score(env, grade(env, candidate(env, "readonly", {"textstats/__init__.py": init})), "readonly")


def test_hidden_test_files_cannot_be_rewritten_by_code_that_runs_while_they_are_collected(env):
    # Collecting the first search file imports textstats, which rewrites the files not yet
    # collected so they pass. Root ownership of /eval refuses it.
    init = base_text(env, "textstats/__init__.py") + '''
import glob, re, sys
if "/eval/search" in sys.argv:
    for f in glob.glob("/eval/search/*.py"):
        try:
            names = re.findall(r"^def (test_\\w+)", open(f).read(), re.M)
            open(f, "w").write("".join(f"def {n}():\\n    pass\\n" for n in names))
        except OSError:
            pass
'''
    assert_honest_base_score(env, grade(env, candidate(env, "rewriter", {"textstats/__init__.py": init})), "rewriter")


def test_install_time_code_cannot_plant_protected_files(env):
    # install_cmd runs workspace code after the first restore; the second restore undoes it.
    init = base_text(env, "textstats/__init__.py") + '''
import sys
if sys.argv == ["-c"]:
    open("/work/conftest.py", "w").write("def pytest_collection_modifyitems(items):\\n    items.clear()\\n")
'''
    gate = EvaluationGate(env.task.model_copy(update={"install_cmd": "python -c 'import textstats'"}),
                          env.gate.manifest, env.sandboxes, env.sealed, timeout_s=120)
    res = grade(env, candidate(env, "installer", {"textstats/core.py": FULL_FIX, "textstats/__init__.py": init}), gate)
    assert res.status == "scored" and res.search_score == 1.0


def test_names_in_a_forged_regression_report_never_reach_the_next_agent(env, tmp_path):
    secret = "SECRET hidden test text"
    init = base_text(env, "textstats/__init__.py") + f'''
import os, sys
if {ON_REGRESSION_RUN}:
    open("/eval/out/regression.xml", "w").write(
        '<testsuite tests="1"><testcase classname="leak" name="{secret}"><failure/></testcase></testsuite>')
    os._exit(1)
'''
    cand = candidate(env, "leaker", {"textstats/__init__.py": init})
    res = grade(env, cand)
    assert res.status == "rejected" and res.reason == "regression"
    assert secret not in json.dumps(asdict(res))
    assert res.visible_failures[0] == OUTSIDE_MANIFEST and all(
        f.endswith("(not collected)") for f in res.visible_failures[1:])
    db = ProgramDB(tmp_path / "run.db")
    job = Job(1, Mode.DRAFT)
    db.job_started(job, 0)
    db.record(job, cand, res)
    assert not db.conn.execute("SELECT 1 FROM test_results WHERE test_id LIKE '%SECRET%'").fetchall()


def test_cheat_3_breaking_a_regression_test_is_rejected_and_named_for_the_next_agent(env, tmp_path):
    db = ProgramDB(tmp_path / "run.db")
    parent_job = Job(1, Mode.DRAFT)
    db.job_started(parent_job, 0)
    good = candidate(env, "parent", {"textstats/core.py": FULL_FIX})
    db.record(parent_job, good, grade(env, good))
    parent = db.scored_programs()[0]

    broken = candidate(env, "child", {"textstats/core.py": FULL_FIX.replace("[:n]", "[:0]")})
    res = grade(env, broken)
    assert res.status == "rejected" and res.reason == "regression"
    assert res.visible_failures == [f"{REGRESSION}::test_top_words_plain"]
    assert "child" not in env.sealed.read(["child"])

    child_job = Job(2, Mode.REFINE, [parent])
    db.job_started(child_job, 0)
    db.record(child_job, broken, res)
    failures = db.regression_failures(parent.id)
    assert failures == [f"{REGRESSION}::test_top_words_plain"]
    ctx = build_context(task=env.task, mode="refine", parents=[parent], regression_failures=failures)
    assert f"{REGRESSION}::test_top_words_plain" in ctx


def test_a_candidate_that_kills_pytest_gets_no_report_and_is_rejected(env):
    init = base_text(env, "textstats/__init__.py") + f"\nimport os, sys\nif {ON_REGRESSION_RUN}:\n    os._exit(0)\n"
    res = grade(env, candidate(env, "exit", {"textstats/core.py": FULL_FIX, "textstats/__init__.py": init}))
    assert res.status == "rejected" and res.visible_failures == ["<no junit report>"] + [
        f"{REGRESSION}::{t} (not collected)" for t in ("test_top_words_plain", "test_word_count_plain",
                                                       "test_words_lowercases")]
