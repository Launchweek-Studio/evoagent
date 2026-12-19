"""Shared data shapes. Dataclasses only, no logic."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# Defined in the finished modules from SPEC.md; re-exported so each type has one definition.
from .agent.stuck import Rung
from .scheduler import Job, Mode

__all__ = ["Candidate", "EvalResult", "Job", "Mode", "Program", "Rung"]


@dataclass(kw_only=True)
class Program:
    """One row of the `programs` table."""
    id: str
    parent_ids: list[str]
    mode: str                          # draft | refine | rewrite | crossover
    status: str                        # scored | rejected | error | quarantined
    search_score: float | None = None
    reject_reason: str | None = None
    notes: str | None = None
    hot_file: str | None = None
    commit_sha: str
    trajectory_path: str
    children: int = 0
    improved_children: int = 0
    critic_verdict: str | None = None
    worker_id: int | None = None
    started_at: float | None = None
    finished_at: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


@dataclass(kw_only=True)
class Candidate:
    """What a worker hands to the gate after `submit`."""
    id: str
    workspace: str                     # path to the agent's final workspace
    commit_sha: str
    trajectory_path: str
    notes: str = ""
    hot_file: str | None = None
    parent_ids: list[str] = field(default_factory=list)
    changed_paths: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass
class EvalResult:
    """The gate's result (SPEC.md gate fields), plus per-test rows for the DB: regression
    and search only, never holdout."""
    status: Literal["scored", "rejected"]
    search_score: float | None = None
    reason: str | None = None
    visible_failures: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    test_results: list[tuple[str, str, str]] = field(default_factory=list)  # (suite, test_id, outcome)
    critic_verdict: str | None = None  # clean | suspicious | violation, when the critic ran
