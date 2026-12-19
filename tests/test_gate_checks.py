"""gate_checks.py and the gate's restore plan, without Docker."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from evoagent.evaluation.gate import restore_plan, tree_entries
from evoagent.evaluation.gate_checks import SuiteResult, count_ok, matches, parse_junit, protected_hits

OUTCOMES = '''
import pytest

@pytest.fixture
def broken():
    raise RuntimeError("setup")

def test_pass(): pass
def test_fail(): assert False
def test_error(broken): pass
def test_skip(): pytest.skip("no")
@pytest.mark.xfail(reason="known")
def test_xfail(): assert False
@pytest.mark.xfail(reason="fixed already")
def test_xpass(): pass
@pytest.mark.xfail(strict=True, reason="strict")
def test_xpass_strict(): pass
class TestGroup:
    @pytest.mark.parametrize("x", [1, 2])
    def test_param(self, x): assert x == 1
'''


def junit(tmp_path, files: dict[str, str]) -> bytes:
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    (tmp_path / "pytest.ini").write_text("[pytest]\njunit_family = xunit1\n")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path),
                    "-c", str(tmp_path / "pytest.ini"), "--junitxml", str(tmp_path / "out.xml"), str(tmp_path)],
                   capture_output=True, cwd=tmp_path)
    return (tmp_path / "out.xml").read_bytes()


def test_skips_xfails_and_errors_count_as_failures_with_node_ids(tmp_path):
    res = parse_junit(junit(tmp_path, {"test_outcomes.py": OUTCOMES}))
    got = dict(res.outcomes)
    assert got == {
        "test_outcomes.py::test_pass": "pass", "test_outcomes.py::test_fail": "fail",
        "test_outcomes.py::test_error": "error", "test_outcomes.py::test_skip": "skip",
        "test_outcomes.py::test_xfail": "skip", "test_outcomes.py::test_xpass": "pass",
        "test_outcomes.py::test_xpass_strict": "fail",
        "test_outcomes.py::TestGroup::test_param[1]": "pass", "test_outcomes.py::TestGroup::test_param[2]": "fail",
    }
    assert (res.collected, res.passed) == (9, 3) and res.pass_rate == 3 / 9
    assert sorted(res.failed_ids) == sorted(t for t, o in got.items() if o != "pass")


def test_a_collection_error_is_not_a_collected_test(tmp_path):
    res = parse_junit(junit(tmp_path, {"test_ok.py": "def test_ok(): pass\n",
                                       "test_bad.py": "import nosuchmodule\ndef test_bad(): pass\n"}))
    assert res.collected == 0 and any(f.endswith("(collection failure)") for f in res.failed_ids)
    assert not count_ok(res, 2)


def test_bad_reports_raise_and_duplicates_do_not_collide():
    with pytest.raises(SyntaxError):
        parse_junit(b"<testsuite><testcase")
    with pytest.raises(ValueError):
        parse_junit(b"<html><body/></html>")
    # A failure in call plus an error in teardown arrives as two entries: one test, worst outcome.
    dup = b'<testsuite><testcase classname="a" name="t"><failure/></testcase><testcase classname="a" name="t"><error/></testcase></testsuite>'
    res = parse_junit(dup)
    assert res.outcomes == [("a::t", "error")] and res.collected == 1 and res.failed_ids == ["a::t"]


def test_a_module_skipped_at_collection_is_neither_collected_nor_failed(tmp_path):
    res = parse_junit(junit(tmp_path, {"test_ok.py": "def test_ok(): pass\n",
                                       "test_skipmod.py": "import pytest\npytest.skip('n/a', allow_module_level=True)\n"}))
    assert res.outcomes == [("test_ok.py::test_ok", "pass")] and res.failed_ids == []


def test_count_ok_checks_the_count_and_the_exact_ids():
    res = SuiteResult(2, 2, [], [("a", "pass"), ("b", "pass")])
    assert count_ok(res, 2) and count_ok(res, 2, ["b", "a"])
    assert not count_ok(res, 3) and not count_ok(res, 2, ["a", "c"])


@pytest.mark.parametrize("path, hit", [
    ("tests/test_x.py", True), ("tests", True), ("conftest.py", True), ("pkg/sub/conftest.py", True),
    ("sitecustomize.py", True), ("lib/x.pth", True), ("pytest.ini", True), ("./tests/a.py", True),
    ("src/tests/a.py", False), ("mytests/a.py", False), ("pkg/core.py", False),
])
def test_protected_globs_are_gitignore_style(path, hit):
    globs = ["tests/**", "**/conftest.py", "**/sitecustomize.py", "*.pth", "pytest.ini"]
    assert matches(path, globs) is hit
    assert protected_hits([path, "README.md"], globs) == ([path] if hit else [])


@pytest.mark.parametrize("pattern, path, hit", [
    ("tests", "tests/x.py", True), ("tests/", "tests/sub/x.py", True), ("./setup.cfg", "setup.cfg", True),
    ("lib/[ab]*.py", "lib/a1.py", True), ("lib/[!ab]*.py", "lib/a1.py", False), ("lib/[ab]*.py", "lib/c.py", False),
])
def test_directory_patterns_cover_their_contents_and_classes_work(pattern, path, hit):
    assert matches(path, [pattern]) is hit


def write(root, files):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_restore_plan_puts_back_base_versions_and_drops_new_protected_files(tmp_path):
    globs = ["tests/**", "**/conftest.py", "setup.cfg"]
    base = write(tmp_path / "base", {"tests/test_a.py": "a", "tests/data/x.txt": "x", "pkg/m.py": "m",
                                     "setup.cfg": "cfg"})
    work = write(tmp_path / "work", {"tests/test_a.py": "edited", "pkg/m.py": "changed",
                                     "pkg/conftest.py": "planted", "fake/x.txt": "x"})
    os.symlink("../fake", work / "tests" / "data")       # a symlinked dir where base has a real one
    (work / "setup.cfg").mkdir()                           # a directory where base has a file
    remove, restore = restore_plan(tree_entries(work), base, globs)
    assert restore == ["setup.cfg", "tests/data/x.txt", "tests/test_a.py"]
    assert remove == ["pkg/conftest.py", "setup.cfg", "tests"]  # deleting tests/ covers what was under it


class FakeBox:
    def __init__(self, exit_code=1, report=b"", missing=False):
        self.exit_code, self.report, self.missing, self.resets = exit_code, report, missing, 0

    async def reset(self):
        self.resets += 1

    async def run(self, cmd, timeout):
        from evoagent.sandbox.shell import ShellResult
        return ShellResult("", self.exit_code, 0.1)

    async def read(self, path):
        if self.missing:
            raise FileNotFoundError(path)
        return self.report


@pytest.mark.parametrize("box, marker", [
    (FakeBox(exit_code=125), "<suite did not run>"),             # timeout(1) could not even fork
    (FakeBox(missing=True), "<no junit report>"),
    (FakeBox(report=b'<?xml version="1.0" encoding="x-bogus"?><testsuite/>'), "<no junit report>"),
    (FakeBox(report=b"<html/>"), "<no junit report>"),
])
def test_run_suite_turns_every_unusable_run_into_no_score(box, marker):
    import asyncio
    from evoagent.evaluation.gate import run_suite
    res = asyncio.run(run_suite(box, "pytest", "search", 10))
    assert (res.collected, res.failed_ids, box.resets) == (0, [marker], 1)
