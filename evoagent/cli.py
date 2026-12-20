"""evoagent command line: init-task, run, status, select.

This module and select_final.py are the only ones that touch the sealed holdout store:
`run` hands it to the gate (which writes it) and `select` to select_final (which reads it).
"""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional

import typer

from .agent.react import Worker
from .config import Config, LLMConfig, TaskSpec, load_config, load_task
from .db import ProgramDB
from .evaluation.critic import AuditedGate, IntegrityCritic
from .evaluation.gate import DockerGateSandboxes, EvaluationGate
from .evaluation.splits import Manifest, prepare_task
from .llm.anthropic_client import PRICES, AnthropicClient
from .llm.base import SpendLimitReached
from .scheduler import Orchestrator
from .sealed import SealedStore
from .sandbox.docker_sandbox import docker_client, remove_registry
from .select_final import select_final, write_report
from .snapshots import Snapshots
from .stagnation import HOT, Policy, StagnationMonitor

app = typer.Typer(help="Agent search runtime built from AIRA2.", no_args_is_help=True, add_completion=False)

CONFIG_OPT = typer.Option(None, "--config", "-c", help="YAML config (defaults: config.example.yaml values)")


def make_llm(cfg: LLMConfig):
    """The LLM client for workers and the critic (tests replace this)."""
    return AnthropicClient(cfg.model, max_tokens=cfg.max_tokens, effort=cfg.effort,
                           max_retries=cfg.max_retries, fallbacks=cfg.fallbacks)


def _config(path: Optional[Path], **overrides) -> Config:
    try:
        cfg = load_config(path) if path else Config()
        return Config.model_validate({**cfg.model_dump(), **{k: v for k, v in overrides.items() if v is not None}})
    except ValueError as exc:  # pydantic's ValidationError is a ValueError
        raise typer.BadParameter(str(exc))


def _task_path(task: Path) -> Path:
    return task / "task.yaml" if task.is_dir() else task


def _load_task(task: Path) -> TaskSpec:
    try:
        return load_task(_task_path(task))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc))


def _sandboxes(cfg: Config, base_dir: Path) -> DockerGateSandboxes:
    sb = cfg.sandbox
    return DockerGateSandboxes(sb.image, base_dir, cpus=sb.cpus, memory=sb.memory, pids_limit=sb.pids_limit)


@contextlib.contextmanager
def _registry_proxy_cleanup():
    """The gate starts the shared registry proxy. Every evoagent command that uses it holds a
    shared lease; the last one out removes it."""
    with open(os.path.join(tempfile.gettempdir(), "evoagent-registry.users"), "w") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        try:
            yield
        finally:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)  # nobody else holds a lease
            except BlockingIOError:
                return
            remove_registry(docker_client())


class FailureBackoff:
    """Wraps the worker: after `after` failed jobs in a row (Docker or the API down), each
    new job waits longer before starting, instead of burning the budget on instant failures."""

    def __init__(self, run_agent, after: int = 4, cap_s: float = 60.0):
        self.run_agent, self.after, self.cap_s, self.streak = run_agent, after, cap_s, 0

    async def __call__(self, job, wid):
        if self.streak >= self.after:
            await asyncio.sleep(min(self.cap_s, 2.0 ** (self.streak - self.after)))
        try:
            cand = await self.run_agent(job, wid)
        except Exception:
            self.streak += 1
            raise
        self.streak = 0
        return cand


class SpendLimit:
    """Wraps the LLM client the workers and the critic share, and adds up what every reply cost.
    New attempts stop once another round of them would probably pass the limit, so the running
    ones can finish. At the limit itself, a running attempt stops before its next call and is
    graded as it stands. Only the critic may go over: an unaudited winner cannot be trusted."""

    def __init__(self, llm, limit_usd: float, workers: int):
        self.llm, self.limit_usd, self.workers = llm, limit_usd, workers
        self.spent, self.attempts, self.calls, self.orch = 0.0, 0, 0, None
        self.reached = self.cut = False

    @property
    def nearly_spent(self) -> bool:
        """About four more average calls for each worker would pass the limit: time to wrap up."""
        return self.spent + 4 * self.workers * self.spent / max(self.calls, 1) > self.limit_usd

    async def complete(self, system, messages, tools):
        if tools and self.spent >= self.limit_usd:  # a worker; the critic sends no tools
            self.cut = True
            raise SpendLimitReached
        resp = await self.llm.complete(system, messages, tools)
        self.attempts += bool(tools) and len(messages) == 1  # an attempt's first reply; a failed call is not one
        self.calls += bool(tools)
        self.spent += resp.cost_usd
        if self.spent + self.workers * self.spent / max(self.attempts, 1) > self.limit_usd:
            self.reached |= time.monotonic() < self.orch.deadline  # or the time budget ended it first
            self.orch.deadline = 0.0  # the dispatcher starts no more jobs
        return resp

    def notice(self) -> str:
        if self.cut:
            return (f"Reached the ${self.limit_usd:.2f} spending limit: attempts still running were stopped early "
                    "and graded as they stood.")
        return (f"Stopped starting new attempts: more would probably pass the ${self.limit_usd:.2f} spending limit."
                if self.reached else "")


def _preflight(cfg: Config, llm) -> None:
    """Fail before the run starts, not one job at a time, if Docker, the image or the API is missing."""
    if cfg.spend_limit_usd and cfg.llm.model not in PRICES:
        raise typer.BadParameter(f"no price is listed for {cfg.llm.model}, so spend_limit_usd cannot work: add it to "
                                 "PRICES in evoagent/llm/anthropic_client.py, or set spend_limit_usd: null")
    try:
        docker_client().images.get(cfg.sandbox.image)
    except Exception as exc:
        raise typer.BadParameter(f"sandbox image {cfg.sandbox.image} unavailable ({exc}); build it with "
                                 f"`docker build -f docker/sandbox.Dockerfile -t {cfg.sandbox.image} docker`")
    if hasattr(llm, "check"):
        try:
            asyncio.run(llm.check())
        except Exception as exc:
            raise typer.BadParameter(f"cannot reach the model {cfg.llm.model}: {exc}")


def _run_meta(run_dir: Path) -> tuple[dict, Config]:
    meta_path = run_dir / "run.json"
    if not meta_path.is_file():
        raise typer.BadParameter(f"{run_dir} is not a run directory (no run.json)")
    meta = json.loads(meta_path.read_text())
    return meta, Config.model_validate(meta["config"])


@app.command("init-task")
def init_task(task: Path = typer.Argument(..., help="task directory or task.yaml"), config: Optional[Path] = CONFIG_OPT):
    """Split the behaviour tests once, quarantine flaky regression tests, write the manifest."""
    cfg, spec = _config(config), _load_task(task)
    with tempfile.TemporaryDirectory() as tmp:
        snap = Snapshots(Path(tmp) / "snap.git")
        base = snap.checkout(snap.import_base(spec.repo, spec.base_ref), Path(tmp) / "base")
        with _registry_proxy_cleanup():
            m = asyncio.run(prepare_task(spec, _sandboxes(cfg, base), split=cfg.split, timeout_s=cfg.command_timeout_s))
    typer.echo(f"Split {sum(len(v) for v in m.files.values())} behaviour test files with seed {m.seed!r}: "
               + ", ".join(f"{k} {len(v)}" for k, v in m.files.items()))
    typer.echo("Graded tests: " + ", ".join(f"{k} {n}" for k, n in m.counts.items())
               + f"; quarantined: {len(m.quarantined)}")
    typer.echo(f"Manifest: {spec.manifest}")


@app.command()
def run(task: Path = typer.Argument(..., help="task directory or task.yaml"), config: Optional[Path] = CONFIG_OPT,
        run_dir: Optional[Path] = typer.Option(None, "--run-dir", help="default: <run_dir>/<task>-<time>"),
        workers: Optional[int] = typer.Option(None, "--workers", help="override config workers"),
        budget: Optional[float] = typer.Option(None, "--budget", help="override config budget_s (seconds)"),
        spend_limit: Optional[float] = typer.Option(None, "--spend-limit", help="override config spend_limit_usd (dollars)"),
        seed: int = typer.Option(0, "--seed")):
    """Run the search: N workers, the gate, the critic and the plateau policy, until the time budget or the spending limit is used up."""
    cfg = _config(config, workers=workers, budget_s=budget, spend_limit_usd=spend_limit)
    task_path = _task_path(task)
    spec = _load_task(task)
    if not (spec.manifest and spec.manifest.is_file()):
        raise typer.BadParameter(f"no manifest for {spec.name}: run `evoagent init-task {task}` first")
    run_dir = run_dir or cfg.run_dir / f"{spec.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    if (run_dir / "programs.db").exists():
        raise typer.BadParameter(f"{run_dir} already holds a run")
    if run_dir.resolve().is_relative_to(spec.repo):
        raise typer.BadParameter(f"run dir {run_dir} is inside the task repo")
    # Its own client: the run uses another event loop, where a connection opened here would be
    # dead and the first call sent (and billed) twice.
    _preflight(cfg, make_llm(cfg.llm))
    llm = make_llm(cfg.llm)
    if cfg.spend_limit_usd:
        llm = SpendLimit(llm, cfg.spend_limit_usd, cfg.workers)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(
        {"task": str(task_path.resolve()), "task_name": spec.name, "started_at": time.time(),
         "config": cfg.model_dump(mode="json")}, indent=2))

    db, sealed = ProgramDB(run_dir / "programs.db"), SealedStore(run_dir / "sealed.db")
    snapshots = Snapshots(run_dir / "snapshots.git")
    worker = Worker(config=cfg, task=spec, snapshots=snapshots, llm=llm, run_dir=run_dir, db=db)
    gate = EvaluationGate(spec, Manifest.load(spec.manifest),
                          _sandboxes(cfg, snapshots.checkout(worker.base_sha, run_dir / "base")),
                          sealed, timeout_s=cfg.command_timeout_s)
    critic = IntegrityCritic(llm, snapshots, goal=spec.goal, jump=cfg.critic_jump, log_path=run_dir / "audits.jsonl")
    orch = Orchestrator(db, FailureBackoff(worker), AuditedGate(gate, critic, db), cfg.workers,
                        cfg.budget_s, cfg.job_timeout_s, seed)
    orch.stagnation = StagnationMonitor(  # the plateau policy, with this run's settings
        window=cfg.plateau.window_per_worker * cfg.workers, min_gain=cfg.plateau.min_gain,
        base=Policy(cfg.temperature, cfg.p_crossover, 0.0), hot=HOT)
    if cfg.spend_limit_usd:
        llm.orch = orch
    typer.echo(f"Run {run_dir}: {cfg.workers} workers, budget {cfg.budget_s:.0f}s, "
               f"spending limit {_limit(cfg)}, model {cfg.llm.model}")
    try:
        with _registry_proxy_cleanup():
            asyncio.run(orch.run())
    finally:  # an interrupted run must not leave jobs 'running' forever
        with db.conn:
            db.conn.execute("UPDATE jobs SET state = 'failed', finished_at = ?, error = 'interrupted' "
                            "WHERE state = 'running'", (time.time(),))
    if cfg.spend_limit_usd and llm.notice():
        typer.echo(llm.notice())
    typer.echo(status_text(run_dir))
    typer.echo(f"\nNext: evoagent select {run_dir}")


def _limit(cfg: Config) -> str:
    return f"${cfg.spend_limit_usd:.2f}" if cfg.spend_limit_usd else "none"


def _category(status: str, reason: Optional[str]) -> str:
    if status == "quarantined":
        return "critic violation"
    reason = reason or status
    for prefix, label in (("regression", "regression"), ("collected", "short count"),
                          ("hidden test report", "report mismatch"), ("install_cmd failed", "install failed")):
        if reason.startswith(prefix):
            return label
    return reason


def status_text(run_dir: Path, top: int = 10) -> str:
    meta, cfg = _run_meta(run_dir)
    db = ProgramDB(run_dir / "programs.db")
    q = db.conn.execute
    jobs = dict(q("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall())
    programs = q("SELECT * FROM programs").fetchall()
    scored = db.scored_programs()
    out = [f"Run {run_dir} | task {meta['task_name']} | {cfg.workers} workers | budget {cfg.budget_s:.0f}s",
           f"Jobs: {jobs.get('running', 0)} running, {jobs.get('done', 0)} done, {jobs.get('failed', 0)} failed",
           "", f"Population: {len(scored)} scored, best first",
           f"{'#':>3}  {'program':<12}  {'mode':<9}  {'search':>7}  {'children':>9}  {'critic':<10}  tokens in/out"]
    for i, p in enumerate(scored[:top], start=1):
        out.append(f"{i:>3}  {p.id:<12}  {p.mode:<9}  {p.search_score:>7.4f}  "
                   f"{p.improved_children:>3}/{p.children:<5}  {p.critic_verdict or '-':<10}  "
                   f"{p.tokens_in or 0}/{p.tokens_out or 0}")

    # Replay every evaluation in completion order through the run's own plateau monitor.
    mon = StagnationMonitor(window=cfg.plateau.window_per_worker * cfg.workers, min_gain=cfg.plateau.min_gain,
                            base=Policy(cfg.temperature, cfg.p_crossover, 0.0), hot=HOT)
    events = [(r["finished_at"] or 0, r["search_score"] if r["status"] == "scored" else None) for r in programs]
    events += [(t or 0, None) for (t,) in q("SELECT finished_at FROM jobs WHERE state = 'failed'")]
    for _, score in sorted(events, key=lambda e: e[0]):
        mon.observe(score)
    pol = mon.policy()
    out += ["", f"Plateau: {'YES' if mon.on_plateau else 'no'} ({mon.since_gain} evaluations without a gain "
                f"of {cfg.plateau.min_gain}, window {mon.window}); policy T={pol.temperature} "
                f"crossover={pol.p_crossover} rewrite={pol.p_rewrite}"]

    rejected = Counter(_category(r["status"], r["reject_reason"]) for r in programs if r["status"] != "scored")
    if jobs.get("failed"):
        rejected["crashed job"] += jobs["failed"]
    out.append("Rejections: " + (", ".join(f"{k} {n}" for k, n in rejected.most_common()) or "none"))

    # From the trajectories, so jobs that failed after spending tokens count too.
    tin = tout = 0
    costs = []
    for traj in sorted((run_dir / "trajectories").glob("*.jsonl")):
        for line in traj.read_text().splitlines():
            if '"kind": "reason"' in line:
                row = json.loads(line)
                tin, tout = tin + (row.get("tokens_in") or 0), tout + (row.get("tokens_out") or 0)
                costs.append(row.get("cost_usd"))
    audits = run_dir / "audits.jsonl"
    rows = [json.loads(line) for line in audits.read_text().splitlines()] if audits.is_file() else []
    out.append(f"Tokens: workers {tin} in / {tout} out; critic {sum(r['tokens_in'] for r in rows)} in / "
               f"{sum(r['tokens_out'] for r in rows)} out over {len(rows)} audits"
               + (f"; {(tin + tout) / len(scored):.0f} worker tokens per scored program" if scored else ""))
    costs += [r.get("cost_usd") for r in rows]
    if None not in costs and cfg.llm.model in PRICES:  # runs made before costs were recorded have none
        out.append(f"Spend: about ${sum(costs):.2f} at list prices; limit {_limit(cfg)}")
    return "\n".join(out)


@app.command()
def status(run_dir: Path = typer.Argument(..., help="a run directory")):
    """Population table, plateau flag, rejections by reason and token spend."""
    typer.echo(status_text(run_dir))


@app.command()
def select(run_dir: Path = typer.Argument(..., help="a run directory"),
           approve: Optional[List[str]] = typer.Option(None, "--approve", help="sign off a suspicious finalist"),
           finalists: Optional[int] = typer.Option(None, "--finalists", min=1, help="override config finalists")):
    """Pick the winner: top finalists by search score, best holdout score wins. Writes report.md."""
    meta, cfg = _run_meta(run_dir)
    sel = select_final(ProgramDB(run_dir / "programs.db"), SealedStore(run_dir / "sealed.db"),
                       k=cfg.finalists if finalists is None else finalists, approved=approve or [])
    typer.echo(write_report(sel, run_dir / "report.md", meta["task_name"]))
    if sel.winner is None:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
