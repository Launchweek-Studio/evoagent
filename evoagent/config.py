"""Run configuration and task specs: pydantic models and YAML loaders."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled key fails instead of being ignored


class LLMConfig(_Strict):
    model: str = "claude-opus-5-5"
    max_tokens: int = Field(16000, gt=0, le=21333)  # SDK limit for non-streaming requests
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    max_retries: int = Field(8, ge=0)               # SDK backoff on 429, 5xx and connection errors
    fallbacks: Literal["default"] | None = "default"  # server-side refusal fallback; null turns it off


class SandboxConfig(_Strict):
    image: str = "evoagent-sandbox:latest"
    cpus: float = Field(2.0, gt=0)
    memory: str = "4g"
    pids_limit: int = Field(512, gt=0)
    # registry: package registries only, via a proxy; bridge: unrestricted. Either is up
    # only for install_cmd and cut before the agent starts.
    network: Literal["none", "registry", "bridge"] = "none"


class StuckConfig(_Strict):
    repeat_limit: int = Field(3, ge=1)
    idle_limit: int = Field(6, ge=1)
    osc_limit: int = Field(2, ge=1)


class PlateauConfig(_Strict):
    window_per_worker: int = Field(3, ge=1)         # window = this x workers evaluations
    min_gain: float = Field(0.01, ge=0)


class SplitConfig(_Strict):
    small: tuple[float, float, float] = (0.6, 0.2, 0.2)
    large: tuple[float, float, float] = (0.8, 0.1, 0.1)
    large_from_files: int = 200


class Config(_Strict):
    workers: int = Field(4, ge=1)
    budget_s: float = Field(6 * 3600, gt=0)
    spend_limit_usd: float | None = Field(10.0, gt=0)  # Claude spend per run, workers and critic; null: no limit
    job_timeout_s: float = Field(45 * 60, gt=0)
    command_timeout_s: float = Field(600, gt=0)
    max_steps: int = Field(60, ge=1)
    max_tool_output_chars: int = Field(8000, ge=200)
    temperature: float = Field(0.2, gt=0)
    p_crossover: float = Field(0.15, ge=0, le=1)
    finalists: int = Field(5, ge=1)
    critic_jump: float = Field(0.3, ge=0)
    run_dir: Path = Path("runs")
    plateau: PlateauConfig = PlateauConfig()
    stuck: StuckConfig = StuckConfig()
    split: SplitConfig = SplitConfig()
    llm: LLMConfig = LLMConfig()
    sandbox: SandboxConfig = SandboxConfig()


class RunnerSpec(_Strict):
    """One evaluator-owned command per suite, run with /work as the working directory."""
    visible: str
    regression: str
    search: str | None = None    # Milestone 3 (gate)
    holdout: str | None = None   # Milestone 3 (gate)


class TaskSpec(_Strict):
    name: str
    repo: Path                   # directory, relative to task.yaml; a git URL is not supported yet
    base_ref: str | None = None  # git ref to snapshot when repo is a git checkout
    goal: str
    install_cmd: str = ""
    visible_tests_dir: Path      # copied read-only into the dev sandbox at /visible_tests
    hidden_dir: Path | None = None             # search + holdout tests and the runner config
    behaviour_tests_dir: Path | None = None    # one behaviour per file; splits.py divides them
    split_seed: str | None = None
    manifest: Path | None = None               # written by splits.py, read by the gate
    runner: RunnerSpec
    protected_globs: list[str]


def _load(path: str | Path, model: type[BaseModel]):
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_config(path: str | Path) -> Config:
    return _load(path, Config)


def load_task(path: str | Path) -> TaskSpec:
    """Load task.yaml and resolve its paths against the file's directory."""
    task = _load(path, TaskSpec)
    base = Path(path).resolve().parent
    task.repo = (base / task.repo).resolve()
    task.visible_tests_dir = (base / task.visible_tests_dir).resolve()
    for name in ("hidden_dir", "behaviour_tests_dir", "manifest"):
        if getattr(task, name) is not None:
            setattr(task, name, (base / getattr(task, name)).resolve())
            if getattr(task, name).is_relative_to(task.repo):  # it would be copied into every agent's /work
                raise ValueError(f"{path}: {name} {getattr(task, name)} is inside repo {task.repo}")
    return task
