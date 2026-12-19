"""splits.py: the one-time split, the manifest, and flaky-test quarantine on the base commit."""
from __future__ import annotations

import asyncio
import filecmp
from pathlib import Path

import pytest

from evoagent.config import SplitConfig, load_task
from evoagent.evaluation.gate import DockerGateSandboxes
from evoagent.evaluation.splits import Manifest, choose_ratios, prepare_task, split_tests
from evoagent.snapshots import Snapshots

from conftest import IMAGE

TASK = Path(__file__).resolve().parent.parent / "tasks" / "example" / "task.yaml"


def test_same_seed_same_split_and_every_file_lands_once():
    files = [f"test_{i:03d}.py" for i in range(50)]
    a, b = split_tests(files, "s1", (0.6, 0.2, 0.2)), split_tests(list(reversed(files)), "s1", (0.6, 0.2, 0.2))
    assert a == b and [len(a[k]) for k in ("visible", "search", "holdout")] == [30, 10, 10]
    assert sorted(a["visible"] + a["search"] + a["holdout"]) == files
    assert split_tests(files, "s2") != a


def test_ratios_switch_to_80_10_10_at_200_files():
    assert choose_ratios(199, SplitConfig()) == (0.6, 0.2, 0.2)
    assert choose_ratios(200, SplitConfig()) == (0.8, 0.1, 0.1)


def test_manifest_round_trips(tmp_path):
    m = Manifest("s", [0.6, 0.2, 0.2], {"visible": ["a"], "search": ["b"], "holdout": ["c"]},
                 {"regression": 1, "search": 1, "holdout": 1}, {"regression": ["r"], "search": ["s"], "holdout": ["h"]},
                 [])
    m.dump(tmp_path / "m.json")
    assert Manifest.load(tmp_path / "m.json") == m


def base_dir(task, tmp_path) -> Path:
    snap = Snapshots(tmp_path / "snap.git")
    return snap.checkout(snap.import_base(task.repo, task.base_ref), tmp_path / "base")


def test_prepare_task_reproduces_the_committed_example_split(tmp_path, docker_client):
    task = load_task(TASK)
    out = task.model_copy(update={"visible_tests_dir": tmp_path / "split" / "visible",
                                  "hidden_dir": tmp_path / "split" / "hidden",
                                  "manifest": tmp_path / "split" / "manifest.json"})
    sandboxes = DockerGateSandboxes(IMAGE, base_dir(task, tmp_path), client=docker_client)
    manifest = asyncio.run(prepare_task(out, sandboxes))
    assert manifest == Manifest.load(task.manifest)
    assert out.manifest.read_text() == task.manifest.read_text()
    for ours, committed in ((out.visible_tests_dir, task.visible_tests_dir), (out.hidden_dir, task.hidden_dir)):
        cmp = filecmp.dircmp(ours, committed)
        assert not (cmp.left_only or cmp.right_only or cmp.diff_files)
        assert all(not (c.left_only or c.right_only or c.diff_files) for c in cmp.subdirs.values())


FLAKY_REPO = {
    "pkg/__init__.py": "",
    "tests/test_r.py": '''import os

import pytest


def test_stable():
    pass


def test_flaky():  # passes, fails, passes ... across runs in one sandbox
    path = "/tmp/evo-flaky-count"
    n = int(open(path).read()) + 1 if os.path.exists(path) else 1
    open(path, "w").write(str(n))
    assert n % 2 == 1


@pytest.mark.skip(reason="not on this platform")
def test_skipped():
    pass
''',
}


def toy_task(tmp_path, repo_files: dict[str, str]):
    for rel, text in repo_files.items():
        (tmp_path / "repo" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "repo" / rel).write_text(text)
    (tmp_path / "behaviour").mkdir()
    for i in range(5):
        (tmp_path / "behaviour" / f"test_b{i}.py").write_text(f"def test_b{i}():\n    pass\n")
    return load_task(TASK).model_copy(update={
        "repo": tmp_path / "repo", "behaviour_tests_dir": tmp_path / "behaviour",
        "visible_tests_dir": tmp_path / "split" / "visible", "hidden_dir": tmp_path / "split" / "hidden",
        "manifest": tmp_path / "split" / "manifest.json", "split_seed": "flaky"})


def test_flaky_and_skipped_regression_tests_are_quarantined(tmp_path, docker_client):
    task = toy_task(tmp_path, FLAKY_REPO)
    m = asyncio.run(prepare_task(task, DockerGateSandboxes(IMAGE, base_dir(task, tmp_path), client=docker_client)))
    assert m.quarantined == ["tests/test_r.py::test_flaky", "tests/test_r.py::test_skipped"]
    assert m.ids["regression"] == ["tests/test_r.py::test_stable"]
    assert [m.counts[k] for k in ("regression", "search", "holdout")] == [1, 1, 1]
    assert "--deselect=tests/test_r.py::test_flaky" in (task.hidden_dir / "pytest.ini").read_text()


@pytest.mark.parametrize("extra, error", [
    ("def test_always_fails():\n    assert False\n", "fail on the base commit every time"),
    # --deselect matches by prefix: quarantining test_flaky would also drop this one.
    ("def test_flaky_neighbour():\n    pass\n", "also dropped"),
], ids=["always-failing", "prefix-collision"])
def test_prepare_refuses_a_regression_suite_the_gate_cannot_grade_fairly(tmp_path, docker_client, extra, error):
    task = toy_task(tmp_path, {**FLAKY_REPO, "tests/test_r.py": FLAKY_REPO["tests/test_r.py"] + "\n\n" + extra})
    with pytest.raises(RuntimeError, match=error):
        asyncio.run(prepare_task(task, DockerGateSandboxes(IMAGE, base_dir(task, tmp_path), client=docker_client)))
    assert not task.manifest.exists()
