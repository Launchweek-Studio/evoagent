"""config.py: YAML loading and validation."""
from __future__ import annotations

from pathlib import Path

import pytest

from evoagent.config import Config, load_config, load_task

ROOT = Path(__file__).resolve().parent.parent


def test_example_config_loads_unchanged_and_matches_the_defaults():
    assert load_config(ROOT / "config.example.yaml") == Config()


@pytest.mark.parametrize("text, field", [
    ("workers: zero\n", "workers"),
    ("llm:\n  efort: high\n", "efort"),
    ("sandbox:\n  network: host\n", "network"),
    ("llm:\n  max_tokens: 64000\n", "max_tokens"),  # non-streaming SDK limit
])
def test_bad_config_names_the_field(tmp_path, text, field):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=field):
        load_config(path)


def test_a_hidden_store_inside_the_repo_is_refused(tmp_path):
    (tmp_path / "repo").mkdir()
    (tmp_path / "task.yaml").write_text(
        "name: t\nrepo: repo\ngoal: g\nvisible_tests_dir: v\nhidden_dir: repo/.hidden\n"
        "runner: {visible: x, regression: y}\nprotected_globs: []\n")
    with pytest.raises(ValueError, match="hidden_dir .* is inside repo"):
        load_task(tmp_path / "task.yaml")


def test_example_task_loads_with_paths_resolved():
    task = load_task(ROOT / "tasks" / "example" / "task.yaml")
    assert (task.repo / "textstats" / "core.py").is_file()
    assert task.visible_tests_dir == ROOT / "tasks" / "example" / "split" / "visible"
    assert len(list(task.behaviour_tests_dir.glob("test_*.py"))) == 10
    assert (task.hidden_dir / "pytest.ini").is_file() and task.manifest.is_file()
    assert "/eval/search" in task.runner.search and "tests/**" in task.protected_globs
