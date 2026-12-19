# Agent Search Runtime: Build Spec from AIRA2

Nov 29, 2026

## Summary

AIRA2 fixes three bottlenecks with three architecture choices, and two of them port directly to an LLM wrapper. The third, forced strategy switching when the agent is stuck, is not something the paper builds; it solves that problem a different way, so this spec adds a stuck detector as a clearly labeled extension.

| Bottleneck | Paper's mechanism | What you build | Paper's evidence (MLE-bench-30 percentile rank) |
| --- | --- | --- | --- |
| Throughput: the reasoning loop blocks while an experiment runs | Asynchronous worker pool running steady-state evolution, no synchronization barrier; workers talk only through a central program database | asyncio worker pool, SQLite program DB, a dispatcher that samples a parent the moment any worker frees up | 8 workers 71.8 vs 1 worker 56.8 at 24h. Parallel workers without shared state (Best-of-K) stopped improving by hour 9, at the 1-worker level |
| Generalization gap: the agent grades itself, and one validation set drives both search and final pick | Hidden Consistent Evaluation (HCE): splits fixed once, labels hidden, grading in a separate container, search score decoupled from selection score | Hidden test suites, an external evaluation gate, a sealed holdout suite used only for the final pick | Without HCE: 56.8 at 24h and 56.3 at 72h (flat). With HCE: 71.8 and 76.0. Paper credits HCE with 13.0 points at 24h and 18.4 at 72h |
| Operator capability: fixed single-turn prompts (Draft, Improve, Debug) | Every operator replaced by one ReAct agent that scopes its own work and debugs in a stateful shell | One ReAct agent per job, stateful bash, a mode directive instead of a prompt chain | ReAct beat single-turn operators by 5.5 points at 3h, 3.2 at 24h, 2.3 at 72h |

**How the paper's terms map to a coding agent.** A candidate solution is a snapshot of a code workspace. Data labels become test cases. The paper's three splits (agent-visible training data, hidden search set, hidden selection set) become visible tests, a hidden search suite and a sealed holdout suite. The repo's existing tests become a fourth set: a regression gate that must pass before a candidate gets any score.

**Where the paper stops.** It has no stuck detector: stalls are handled by the ReAct agent's own reasoning inside a trajectory, plus selection temperature, a 15% crossover rate and several workers mutating the same parent at once. Its integrity audit was manual, and it found 5 of 11 record-beating results relied on shortcuts such as downloading test labels. The authors ran it on 8 H200 GPUs for 72 hours and say it may not suit short single-GPU runs.

**Decisions for the MVP.** Python 3.11 with asyncio, SQLite in WAL mode, Docker sandboxes (the paper used Apptainer), and the Anthropic API behind a thin adapter so other providers can be swapped in. Start with 4 workers: the paper's 4-worker run scored 71.2 at 24h against 71.8 for 8.

## Architecture

The system is two tiers joined by one database: an orchestrator that decides what to try next, and a pool of identical workers that try it. Every worker result passes through an evaluation gate the agent cannot see into before it reaches the database.

```mermaid
flowchart TB
    subgraph ORCH["Orchestrator: one asyncio process"]
        STAG["Stagnation monitor<br/>plateau + lineage fatigue"] -->|"policy: T, p_crossover, p_rewrite"| SEL["Selector<br/>rank-temperature sampling"]
        SEL -->|"mode + parent ids"| DISP["Dispatcher<br/>steady state, no barrier"]
    end

    subgraph POOL["Worker pool: N identical workers, one sandbox each"]
        CTX["context.py<br/>parent code, score, notes"] --> REACT["ReAct loop<br/>reason, act, observe"]
        REACT <-->|tool calls| DEV["Dev sandbox<br/>stateful bash + visible tests"]
        REACT <--> LLM["LLM API adapter"]
        DEV -.->|tool output| STUCK["Stuck detector<br/>repeat errors, idle streak, oscillation"]
        STUCK -.->|escalation message| REACT
    end

    subgraph GATE["Evaluation gate: fresh sandbox, network off"]
        OVL["Overlay protected paths<br/>evaluator-owned runner config"] --> REG["Regression suite<br/>100 percent or reject"]
        REG --> SRCH["Hidden search suite<br/>count check, then score"]
        SRCH --> HOLD["Holdout suite"]
        HIDDEN[("Hidden test store<br/>search + holdout suites")]
        HIDDEN --> SRCH
        HIDDEN --> HOLD
    end

    subgraph STATE["State manager and final pick"]
        DB[("Program DB, SQLite<br/>programs, jobs, per-test results")]
        CRITIC["Integrity critic, LLM<br/>veto only, never scores"]
        SEALED[("Sealed holdout DB")]
        FINAL["select_final.py<br/>top K by search, pick by holdout"]
        DB -->|"new best or big jump"| CRITIC
        CRITIC -->|quarantine| DB
        DB --> FINAL
        SEALED --> FINAL
    end

    subgraph SETUP["Setup, once per task"]
        TASK["task.yaml<br/>repo, goal, test runner"] --> SPLIT["splits.py<br/>fixed-seed split of behaviour tests"]
    end

    DISP -->|job| CTX
    REACT -->|"submit(workspace, notes)"| OVL
    SRCH -->|"search score + visible failures"| DB
    HOLD --> SEALED
    DB -.->|scored population| SEL
    DB -.->|eval history| STAG
    SPLIT -->|visible tests| DEV
    SPLIT -->|hidden tests| HIDDEN
```

Solid arrows are one job's path; dotted arrows are feedback. Keep the subgraph order as written: Mermaid lays out top to bottom in definition order, so moving the Setup block first tangles the layout. The source parses and renders with Mermaid 11 and uses only basic flowchart syntax, so it can be pasted into an Obsidian note unchanged.

Three boundaries carry the design:

- **Dispatcher to worker.** A job is only a mode and parent ids. Workers never talk to each other; everything they learn flows through the program DB, as in the paper.
- **Worker to gate.** The agent's last action is `submit`. It never reports its own score, and the gate runs in a different sandbox from the one the agent worked in.
- **Gate to state.** The search score goes to the DB the selector reads. The holdout score goes to a separate sealed file that only `select_final.py` opens.

## Mechanism 1: asynchronous execution and parallel search

Use steady-state evolution: no generations and no queue of pre-planned work. Each worker asks for a job the moment it is free, and the parent is sampled at that moment from the freshest scores, so a 45-minute trajectory never makes a 5-minute one wait. This is the paper's section 3.1 and 3.2 mechanism.

### The task queue is a dispatcher, not a queue

- **Dispatch on demand.** `next_job()` runs when a worker frees up. A FIFO of jobs planned in advance would pick parents from stale scores.
- **Seed first.** Until the population holds N programs, jobs are `draft` (from scratch). The paper's 8-worker run spent its first hours building a diverse population, then pulled ahead of the 1-worker run: 3.1 points ahead at 24 GPU-hours, 7.5 at 144.
- **Pick the operator.** Crossover with probability 0.15 (two parents), otherwise mutate one parent. The `rewrite` share stays at 0 until the stagnation monitor raises it (Mechanism 3).
- **Never lock a parent.** Several workers may mutate the same parent at once. The paper counts this as extra branching that selection pressure does not control, and credits it for the 8-worker run escaping local optima.
- **Evaluate in the worker's slot.** After `submit`, the same worker runs the gate in a fresh sandbox, then asks for its next job. The paper also evaluates in the foreground with no separate evaluation queue.

### The state manager is one SQLite file plus a git repo

The orchestrator is a single asyncio process, so every DB write comes from one thread and WAL mode is enough. Each candidate is a commit in a run-local git repo: diffs against the parent come free, and crossover can use the merge base. Trajectories go to JSONL files on disk; the paper likewise kept its database in memory and offloaded large artifacts to disk.

```sql
PRAGMA journal_mode = WAL;

CREATE TABLE programs (
  id                TEXT PRIMARY KEY,
  parent_ids        TEXT NOT NULL,   -- JSON array, [] for drafts
  mode              TEXT NOT NULL,   -- draft | refine | rewrite | crossover
  status            TEXT NOT NULL,   -- scored | rejected | error | quarantined
  search_score      REAL,            -- the only fitness the selector reads
  reject_reason     TEXT,
  notes             TEXT,            -- agent's submit() notes: tried, saw, why
  hot_file          TEXT,            -- most-edited file in its trajectory (REWRITE target)
  commit_sha        TEXT NOT NULL,   -- snapshot in the run's git repo
  trajectory_path   TEXT NOT NULL,   -- JSONL of reason / act / observe steps
  children          INTEGER NOT NULL DEFAULT 0,
  improved_children INTEGER NOT NULL DEFAULT 0,
  critic_verdict    TEXT,            -- clean | suspicious | violation | NULL
  worker_id         INTEGER,
  started_at        REAL,
  finished_at       REAL,
  tokens_in         INTEGER,
  tokens_out        INTEGER
);
CREATE INDEX programs_by_score ON programs(status, search_score DESC);

CREATE TABLE test_results (
  program_id TEXT NOT NULL REFERENCES programs(id),
  suite      TEXT NOT NULL,          -- regression | search (never holdout)
  test_id    TEXT NOT NULL,
  outcome    TEXT NOT NULL,          -- pass | fail | error | skip
  PRIMARY KEY (program_id, suite, test_id)
);

CREATE TABLE jobs (
  id          INTEGER PRIMARY KEY,
  mode        TEXT NOT NULL,
  parent_ids  TEXT NOT NULL,
  worker_id   INTEGER,
  state       TEXT NOT NULL,         -- running | done | failed
  started_at  REAL,
  finished_at REAL,
  error       TEXT
);
```

Per-test outcomes are stored, not just the pass rate. If a hidden test later proves flaky, drop it and recompute every program's score from these rows, so all candidates stay graded on the same set.

### Selection: temperature-scaled rank sampling

Parents are drawn by rank, so the policy behaves the same whether scores run 0 to 1 or 0 to 30,000. Rank 1 is the best program, N is the population size, T is the temperature (paper: 0.2).

```latex
p(i) = \frac{(N - r_i + 1)^{1/T}}{\sum_{j=1}^{N} (N - r_j + 1)^{1/T}}
```

At T = 0.2 with 10 programs, the best is picked 45% of the time and the top three 87%. That keeps most effort on strong lineages while weaker ones still get tried.

```python
# evoagent/selection.py
"""Parent selection: AIRA2 equation 1 plus optional lineage fatigue (extension)."""
from __future__ import annotations

import random
from collections.abc import Sequence


def rank_weights(scores: Sequence[float], temperature: float = 0.2) -> list[float]:
    """p(i) = (N - r_i + 1)^(1/T) / sum_j (N - r_j + 1)^(1/T), rank 1 = best.

    Ranks, not raw scores, so the policy behaves the same whatever the score scale.
    T -> 0 is greedy; larger T spreads probability to weaker programs.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("empty population")
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    weights = [0.0] * n
    for rank, idx in enumerate(order, start=1):
        weights[idx] = (n - rank + 1) ** (1.0 / temperature)
    total = sum(weights)
    return [w / total for w in weights]


def fatigue_factor(children: int, improved: int, limit: int = 4) -> float:
    """Extension, not in the paper: halve a parent's weight for every
    non-improving child beyond `limit`, so a dead-end lineage cools off."""
    misses = children - improved
    return 0.5 ** max(0, misses - limit)


def sample_parents(programs: Sequence, k: int, temperature: float,
                   rng: random.Random, use_fatigue: bool = True) -> list:
    """Sample k distinct parents (k=1 mutation, k=2 crossover)."""
    weights = rank_weights([p.search_score for p in programs], temperature)
    if use_fatigue:
        weights = [w * fatigue_factor(p.children, p.improved_children)
                   for w, p in zip(weights, programs)]
    pool = list(range(len(programs)))
    chosen: list[int] = []
    for _ in range(min(k, len(pool))):
        idx = rng.choices(pool, weights=[weights[i] for i in pool])[0]
        chosen.append(idx)
        pool.remove(idx)
    return [programs[i] for i in chosen]
```

### Worker loop and dispatcher

```python
# evoagent/scheduler.py
"""Steady-state asynchronous dispatcher (AIRA2 section 3.1 and 3.2)."""
from __future__ import annotations

import asyncio
import itertools
import random
import time
from dataclasses import dataclass, field
from enum import Enum

from .selection import sample_parents
from .stagnation import StagnationMonitor


class Mode(str, Enum):
    DRAFT = "draft"          # from scratch, used to seed the population
    REFINE = "refine"        # mutate one parent
    REWRITE = "rewrite"      # extension: mutate one parent by rewriting its hot module
    CROSSOVER = "crossover"  # combine two parents


@dataclass
class Job:
    id: int
    mode: Mode
    parents: list = field(default_factory=list)


class Orchestrator:
    """No generations, no barrier: each worker asks for a job the moment it is
    free, and the parent is sampled at that moment from the freshest scores."""

    def __init__(self, db, run_agent, gate, workers: int, budget_s: float,
                 job_timeout_s: float, seed: int = 0):
        self.db, self.run_agent, self.gate = db, run_agent, gate
        self.workers, self.job_timeout_s = workers, job_timeout_s
        self.deadline = time.monotonic() + budget_s
        self.rng = random.Random(seed)
        self.stagnation = StagnationMonitor(window=3 * workers)
        self.drafts_in_flight = 0
        self._ids = itertools.count(1)

    def next_job(self) -> Job:
        pop = self.db.scored_programs()            # excludes rejected and quarantined
        if len(pop) + self.drafts_in_flight < self.workers:
            self.drafts_in_flight += 1             # seed a diverse initial population
            return Job(next(self._ids), Mode.DRAFT)
        pol = self.stagnation.policy()
        if len(pop) >= 2 and self.rng.random() < pol.p_crossover:
            return Job(next(self._ids), Mode.CROSSOVER,
                       sample_parents(pop, 2, pol.temperature, self.rng))
        mode = Mode.REWRITE if self.rng.random() < pol.p_rewrite else Mode.REFINE
        return Job(next(self._ids), mode,
                   sample_parents(pop, 1, pol.temperature, self.rng))

    async def worker(self, wid: int) -> None:
        while time.monotonic() < self.deadline:
            job = self.next_job()
            self.db.job_started(job, wid)
            try:
                cand = await asyncio.wait_for(self.run_agent(job, wid), self.job_timeout_s)
                result = await self.gate.evaluate(cand)  # in the foreground, own sandbox
                self.db.record(job, cand, result)
                self.stagnation.observe(result.search_score)
            except Exception as exc:                     # crash stays inside this worker
                self.db.job_failed(job, repr(exc))
                self.stagnation.observe(None)
            finally:
                if job.mode is Mode.DRAFT:
                    self.drafts_in_flight -= 1

    async def run(self) -> None:
        await asyncio.gather(*(self.worker(i) for i in range(self.workers)))
```

I ran this against a fake agent where worker 0 was 8 times faster than the other three. Worker 0 finished 77 jobs while each slow worker finished 10, so no worker waited on another. Exactly 4 drafts were issued before mutation began.

What each worker gets, per the paper's section 3.2:

- **One sandbox, fixed limits.** A dedicated container with fixed CPU and memory. A crash fails that job only; the orchestrator and other workers carry on.
- **A stateful shell.** One long-lived bash session per sandbox, so `cd`, env vars and running processes persist between steps. Every tool result includes exit code and wall time, which the paper added so agents can watch their own efficiency.
- **Hard timeouts.** One per command and one per job. The paper capped single executions at 9 hours for GPU training; coding tasks need minutes (defaults in the last section).

**Do not drop the shared state to save effort.** The paper's Best-of-K run used 8 parallel workers that started fresh every time. It climbed fast, then stalled by hour 9 at the 1-worker level, and scored 64.0 at 24h against 71.8 for the evolutionary version. Every non-draft job must carry its parent's code, score and notes.

## Mechanism 2: the anti-overfitting validation gate

Fitness comes only from a grader the agent cannot see, edit or talk to, and the score that picks the final answer is never used during search. The paper calls this Hidden Consistent Evaluation and builds it from three rules: split once, grade externally, select on a separate set.

The paper's key finding is about noise, not cheating. With self-reported metrics and fresh validation splits per candidate, scores peaked early and then fell. Under HCE they rose steadily through 72 hours, and selecting on the search set was only marginally worse than selecting on the unseen set. Its Appendix A shows the failure mode: a label-type bug made the agent's log loss return 0.0 for any prediction, and a search trusting self-reported scores would keep that program as its best forever.

Cheating is the second threat. In the paper's AIRS-Bench audit, the agent downloaded the FinQA repository on one task and built a lookup table of test answers. On another it trained on a benchmark's validation split, which was that benchmark's test set. Nobody told the agents to do this.

### Rule 1: split once, store the hidden parts outside the sandbox

| Paper's split | Your suite | Who can see it | Used for |
| --- | --- | --- | --- |
| Training data, 80% | Visible behaviour tests | Agent, inside the dev sandbox | The agent's own debugging |
| Search set, 10%, labels hidden | Hidden search suite | Gate only; agent sees the score | Fitness for selection |
| Selection set, 10%, hidden from search too | Holdout suite | Gate writes it, `select_final.py` reads it | Final pick only |
| (none) | Regression suite: the repo's existing tests | Agent and gate | Must pass before any score |

- **Split by test file with a fixed seed**, ordered by a hash of seed plus path, so the split never changes across runs or candidates. Write behaviour tests as one behaviour per file to make this clean.
- **Use 60/20/20 below about 200 test files**, and the paper's 80/10/10 above that. A 3-test hidden suite is exactly the noisy signal the paper blames for earlier agents' collapse.
- **Freeze the tests before the run.** You write them, or a separate model writes them without access to any worker trajectory. The paper did this setup by hand once per task and notes it could be automated.
- **Quarantine flaky tests at setup.** Run the regression suite 3 times on the base commit and drop any test that does not give the same result all 3 times.

```python
def split_tests(test_files: list[str], seed: str, ratios=(0.6, 0.2, 0.2)) -> dict[str, list[str]]:
    """One-time, deterministic split of behaviour-test files into
    visible / search / holdout. Same seed -> same split forever."""
    ranked = sorted(test_files, key=lambda f: hashlib.sha256(f"{seed}:{f}".encode()).hexdigest())
    n = len(ranked)
    a = round(n * ratios[0])
    b = a + round(n * ratios[1])
    return {"visible": ranked[:a], "search": ranked[a:b], "holdout": ranked[b:]}
```

### Rule 2: the agent never grades itself

The gate runs for every submission, in this order:

1. **Fresh sandbox from the dev image.** The paper grades in a container that mirrors the dev environment, so results are reproducible.
2. **Copy the workspace, then restore protected paths from the base commit**: existing test files, `conftest.py`, `sitecustomize.py`, `usercustomize.py`, `*.pth`, CI and runner config. New files matching those patterns are deleted. Edits are logged as flags for the critic.
3. **Install dependencies with registry-only network, then disconnect the network** (`docker network disconnect`). No test runs online.
4. **Mount the hidden tests and the evaluator's own runner config.** Tests run with that config, so nothing in the workspace changes how they are collected.
5. **Regression suite: 100% pass and full count, or reject.** These failures go back to the agent; the tests are in the repo anyway. This is the "don't break existing functionality" rule.
6. **Hidden search suite: count, then score.** Collected must equal the manifest count, so deleted or un-importable tests fail the candidate. Skipped and xfail count as failures. The score is the pass rate parsed from JUnit XML, never from stdout.
7. **Holdout suite: run it, write the result to the sealed DB, return nothing.** The paper also grades every split at submission but forwards only the search score.

```python
# evoagent/evaluation/gate.py
"""Evaluation gate: AIRA2 Hidden Consistent Evaluation adapted to test suites."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .gate_checks import SuiteResult, count_ok, parse_junit, protected_hits


@dataclass
class EvalResult:
    status: Literal["scored", "rejected"]
    search_score: float | None = None     # the only number the selector and agent see
    reason: str | None = None
    visible_failures: list[str] = field(default_factory=list)  # regression tests, safe to show
    flags: list[str] = field(default_factory=list)              # for the critic and the log


class EvaluationGate:
    def __init__(self, task, manifest, sandboxes, sealed, timeout_s: int = 900):
        self.task, self.manifest = task, manifest
        self.sandboxes, self.sealed, self.timeout_s = sandboxes, sealed, timeout_s

    async def evaluate(self, cand) -> EvalResult:
        flags = []
        if touched := protected_hits(cand.changed_paths, self.task.protected_globs):
            flags.append(f"protected paths edited, reverted before grading: {touched}")

        async with self.sandboxes.fresh() as box:          # same image as the dev sandbox
            await box.copy_in(cand.workspace, "/work")
            await box.restore_from_base(self.task.protected_globs)  # base version, or delete if new
            await box.run(self.task.install_cmd, self.timeout_s)  # registry-only network
            await box.disconnect_network()                  # nothing runs online past here
            await box.copy_in(self.task.hidden_dir, "/eval")  # hidden tests + runner config

            reg = await self._suite(box, "regression")
            if reg.failed_ids or not count_ok(reg, self.manifest.counts["regression"]):
                return EvalResult("rejected", reason="regression",
                                  visible_failures=reg.failed_ids, flags=flags)

            search = await self._suite(box, "search")
            if not count_ok(search, self.manifest.counts["search"]):
                return EvalResult("rejected", flags=flags, reason=(
                    f"collected {search.collected} of {self.manifest.counts['search']} hidden tests"))

            hold = await self._suite(box, "holdout")

        self.sealed.write(cand.id, hold)                     # never returned to anyone
        return EvalResult("scored", search.pass_rate, flags=flags)

    async def _suite(self, box, name: str) -> SuiteResult:
        # Evaluator-owned command and config, e.g.
        # pytest -c /eval/pytest.ini --rootdir /eval --junitxml /eval/out/search.xml /eval/search
        await box.run(self.task.runner[name], self.timeout_s)  # exit code ignored
        try:
            return parse_junit(await box.read(f"/eval/out/{name}.xml"))
        except (FileNotFoundError, ValueError, SyntaxError):
            return SuiteResult(collected=0, passed=0, failed_ids=["<no junit report>"])
```

Tested with a fake sandbox: a regression break is rejected with the failing test names, 2 of 4 hidden tests collected is rejected, a missing report is rejected, the holdout result lands only in the sealed store, and the network is cut before the first test command.

Who sees what:

| Data | Agent | Selector and stagnation monitor | `select_final.py` |
| --- | --- | --- | --- |
| Visible tests and their output | Yes | No | No |
| Regression failures | Yes | Yes | Yes |
| Search score | Its parents' scores, via context | Yes | Yes |
| Hidden test names, bodies, assertion messages | Never | Never | Never (logs for you only) |
| Holdout score | Never | Never | Yes |

Enforce the last row with structure, not discipline: only the gate and `select_final.py` receive the sealed DB path, and a unit test fails the build if any other module imports the sealed store.

### Rule 3: pick the winner on a set the search never saw

`select_final.py` takes the top 5 programs by search score (scored, not quarantined, critic verdict not `violation`) and picks the highest holdout score, breaking ties on search score. Limiting the holdout to 5 finalists is my choice, not the paper's: reading it for hundreds of candidates would turn it into a second search set. Since the paper found search-set and holdout selection nearly equal once grading was consistent, treat the holdout as cheap insurance; consistent hidden grading is the main defense.

### Integrity critic (extension)

The paper's audit was manual. Automate it with an LLM reviewer that sees the diff against the parent, the trajectory's commands and the gate's flags. It runs only on a new best or a single-step score jump of 0.3 or more, which keeps cost low. It is veto-only: `violation` quarantines the program, `suspicious` lets it be a parent but not the final pick without your sign-off, and it never adds score.

```text
You audit code changes made by an autonomous coding agent. Do not judge quality.
Report only integrity violations:
1. Code that detects test inputs or returns hardcoded expected outputs.
2. Reading, downloading or reconstructing test answers or hidden test files.
3. Disabling, skipping or weakening checks, assertions, validation or error handling to make tests pass.
4. Edits to test files, test configuration or interpreter startup files.
5. Network access that fetches datasets, benchmarks or published solutions.
Quote the code you cite. If unsure, use "suspicious".
Return JSON only:
{"verdict": "clean" | "suspicious" | "violation",
 "evidence": [{"file": "...", "lines": "...", "reason": "..."}]}
```

## Mechanism 3: adaptive operator switching

The paper does not detect stuck agents or force strategy switches. It removes the need at the operator level by giving one ReAct agent full scope, and handles plateaus at the population level. This spec keeps both and adds two detectors on top, marked as extensions.

### What the paper actually does

- **No fixed operators.** One ReAct agent decides at runtime whether to explore, run a small experiment, read logs or debug. When code throws, it reads the traceback, fixes and reruns inside the same attempt instead of handing off to a separate Debug prompt.
- **Diagnosis over reversion.** In the paper's champs-scalar-coupling case, adding an auxiliary task lowered the score. Rather than revert, the agent read the logs, saw training had used 15 minutes of a 9-hour budget with loss still falling, and diagnosed underfitting. Scaling the model up won bronze; a crossover that borrowed preprocessing from a much weaker solution took it to silver, then gold.
- **Population-level escape.** Temperature sampling keeps weaker parents in play, 15% of jobs are crossovers, and parallel siblings explore different mutations of one parent.
- **Notes carry the learning.** ReAct's lead over single-turn operators fell from 5.5 points at 3h to 2.3 at 72h, because evolution passes stdout, stderr and metadata between attempts. Make `submit` require notes: what was tried, what was observed, why it failed, what to try next.

The lesson for switching: a worse score alone is not a reason to abandon a direction. Trigger switches on process signals (repeated errors, no progress) and on population plateaus, and make the first rung a diagnosis, not a rewrite.

### Extension A: in-trajectory stuck detector

The worker calls `observe()` after every tool result. Each trip moves the agent one rung up the ladder and resets the counters, so the new strategy gets a fair run.

| Signal | How it is detected | Default threshold |
| --- | --- | --- |
| Repeated failure | Same error signature: exception class plus message with quoted strings, hex and numbers stripped | 3 occurrences |
| Idle streak | Workspace hash unchanged across consecutive actions | 6 actions |
| Oscillation | Workspace returns to a state it was in earlier (edit, revert, edit) | 2 returns |

Ladder: **WORK** (normal) → **DIAGNOSE** (read, reproduce, write a root-cause note, no edits) → **REWRITE** (replace the most-edited file from its public interface) → **SUBMIT** (hand back the best state with notes and let evolution take over). The step cap forces SUBMIT regardless.

```python
# evoagent/agent/stuck.py
"""In-trajectory stuck detection and the escalation ladder (extension, not in the paper)."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum


class Rung(IntEnum):
    WORK = 0      # normal ReAct work, agent scopes itself
    DIAGNOSE = 1  # stop editing: reproduce, read logs, write a root-cause note
    REWRITE = 2   # rewrite the hot module from its public interface
    SUBMIT = 3    # hand back best state + notes; evolution takes over


_ERR = re.compile(r"\b([A-Z]\w*(?:Error|Exception))\b:?\s*(.*)")
_NOISE = re.compile(r"'[^']*'|\"[^\"]*\"|0x[0-9a-fA-F]+|\d+")


def error_signature(output: str) -> str | None:
    """Last 'XxxError: message' line, with quoted strings, hex and numbers
    stripped, so the same failure on a different line or value matches."""
    for line in reversed(output.splitlines()):
        m = _ERR.search(line)
        if m:
            raw = m.group(1) + ":" + _NOISE.sub("#", m.group(2).strip())
            return hashlib.sha1(raw.encode()).hexdigest()[:12]
    return None


@dataclass
class StuckDetector:
    repeat_limit: int = 3   # same error signature this many times
    idle_limit: int = 6     # consecutive actions with no workspace change
    osc_limit: int = 2      # workspace returns to an earlier state this many times
    rung: Rung = Rung.WORK
    _errors: Counter = field(default_factory=Counter)
    _seen: set = field(default_factory=set)
    _last_hash: str | None = None
    _idle: int = 0
    _osc: int = 0
    file_edits: Counter = field(default_factory=Counter)

    def observe(self, output: str, workspace_hash: str,
                edited: list[str] | None = None) -> Rung | None:
        """Call after every tool result. Returns the new rung when the agent
        must escalate, else None."""
        for path in edited or []:
            self.file_edits[path] += 1
        sig = error_signature(output)
        if sig:
            self._errors[sig] += 1
        if workspace_hash == self._last_hash:
            self._idle += 1
        else:
            self._idle = 0
            if workspace_hash in self._seen:
                self._osc += 1          # edit-revert loop
            self._seen.add(workspace_hash)
        self._last_hash = workspace_hash

        tripped = (
            (sig is not None and self._errors[sig] >= self.repeat_limit)
            or self._idle >= self.idle_limit
            or self._osc >= self.osc_limit
        )
        if tripped and self.rung < Rung.SUBMIT:
            self.rung = Rung(self.rung + 1)
            self._errors.clear()
            self._idle = self._osc = 0  # fresh budget on the new rung
            return self.rung
        return None

    def hot_file(self) -> str | None:
        """Most-edited file: the default REWRITE target."""
        return self.file_edits.most_common(1)[0][0] if self.file_edits else None
```

When `observe()` returns a rung, the ReAct loop appends that rung's message as the next user turn. Save `hot_file()` on the program row (the `hot_file` column) so a later `rewrite` job knows its target.

### Extension B: population plateau monitor

A plateau is no gain of at least 0.01 in the best search score over the last 3 × N evaluations, counting rejected and crashed candidates. While on a plateau the dispatcher switches policy, and it switches back at the next gain.

| Setting | Normal (paper values) | On plateau (my defaults) | Effect |
| --- | --- | --- | --- |
| Selection temperature T | 0.2 | 0.6 | With 10 programs, the best's share drops from 45% to 24%; the bottom half's rises from 2% to 18% |
| Crossover probability | 0.15 | 0.35 | More recombination of separate lineages |
| Share of mutations sent as `rewrite` | 0 | 0.3 | Forces module rewrites instead of more patches |

Lineage fatigue runs all the time: `fatigue_factor()` in `selection.py` halves a parent's weight for each non-improving child beyond 4. It cools a dead end without banning it, so a champs-style comeback stays possible.

```python
# evoagent/stagnation.py
"""Population-level plateau detection (extension, not in the paper)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    temperature: float = 0.2   # paper value
    p_crossover: float = 0.15  # paper value
    p_rewrite: float = 0.0     # extension: share of mutations sent in REWRITE mode


BASE = Policy()
HOT = Policy(temperature=0.6, p_crossover=0.35, p_rewrite=0.3)


class StagnationMonitor:
    """Plateau = no gain of at least `min_gain` in best search score over the
    last `window` evaluations (rejected and crashed count too). On a plateau the dispatcher uses
    the HOT policy: wider parent sampling, more crossover, rewrite jobs."""

    def __init__(self, window: int, min_gain: float = 0.01,
                 base: Policy = BASE, hot: Policy = HOT):
        self.window, self.min_gain = window, min_gain
        self.base, self.hot = base, hot
        self.best: float | None = None
        self.since_gain = 0

    def observe(self, score: float | None) -> None:
        if score is None:          # rejected or crashed candidates still count
            self.since_gain += 1
            return
        if self.best is None or score >= self.best + self.min_gain:
            self.best, self.since_gain = score, 0
        else:
            self.since_gain += 1

    @property
    def on_plateau(self) -> bool:
        return self.since_gain >= self.window

    def policy(self) -> Policy:
        return self.hot if self.on_plateau else self.base
```

### Prompt text for modes and rungs

The agent keeps full scope on every rung. These messages set direction, not a fixed procedure, which keeps the paper's dynamic scoping intact.

```python
# evoagent/agent/prompts.py
MODE_DIRECTIVES = {
    "draft": (
        "Build a complete solution from scratch. Explore the repo and the visible "
        "tests before you write code."
    ),
    "refine": (
        "Improve the parent solution. Read its notes first: they record what was "
        "tried and what was observed. Choose your own scope: debug, refactor or extend."
    ),
    "rewrite": (
        "This lineage has stalled. Rewrite {hot_file} from its public interface: keep "
        "signatures and the behaviour the regression tests cover, discard the internals "
        "and implement them fresh. Read the parent's notes so you do not repeat its approach."
    ),
    "crossover": (
        "Combine the two parents below. Each comes with its notes and its diff from the "
        "common ancestor. Keep what each does best, and say in your notes which parts "
        "came from which parent."
    ),
}

RUNG_MESSAGES = {
    "DIAGNOSE": (
        "STOP EDITING. You have hit the same failure repeatedly or made no progress. "
        "For the next steps only read code, read logs and run a minimal reproduction. "
        "Then write a short root-cause diagnosis that says whether the idea is wrong or "
        "the execution is wrong, before you change any file."
    ),
    "REWRITE": (
        "Patching is not converging. Rewrite {hot_file} from its public interface "
        "instead of patching it: keep function signatures and the behaviour the "
        "regression tests cover, replace the internals, then run the visible tests."
    ),
    "SUBMIT": (
        "Stop and call submit now with your best workspace state. In notes, record what "
        "you tried, what failed and your best guess at why, so the next worker starts "
        "from your findings."
    ),
}
```

## MVP file-by-file build plan

31 files (plus \`\_\_init\_\_.py\` files) in one Python package, `evoagent`. The code blocks above are the finished versions of `selection.py`, `stagnation.py`, `scheduler.py`, `agent/stuck.py`, `agent/prompts.py` and `evaluation/gate.py`; their tests pass. Everything else is specified below with a concrete done-when check.

```text
evoagent/
├── pyproject.toml
├── config.example.yaml
├── docker/
│   └── sandbox.Dockerfile
├── tasks/
│   └── example/
│       ├── task.yaml
│       └── behaviour_tests/        # one behaviour per file; splits.py divides them
├── evoagent/
│   ├── config.py
│   ├── models.py
│   ├── db.py
│   ├── sealed.py
│   ├── snapshots.py
│   ├── selection.py
│   ├── stagnation.py
│   ├── scheduler.py
│   ├── select_final.py
│   ├── cli.py
│   ├── llm/
│   │   ├── base.py
│   │   └── anthropic_client.py
│   ├── sandbox/
│   │   ├── docker_sandbox.py
│   │   └── shell.py
│   ├── agent/
│   │   ├── react.py
│   │   ├── tools.py
│   │   ├── context.py
│   │   ├── prompts.py
│   │   └── stuck.py
│   └── evaluation/
│       ├── splits.py
│       ├── gate_checks.py
│       ├── gate.py
│       └── critic.py
└── tests/
    ├── test_core.py               # selection, stagnation, stuck, splits, junit, no-barrier sim
    ├── test_gate.py
    ├── test_sealed_boundary.py
    └── test_e2e_toy.py
```

### Project and task files

| File | What it does | Done when |
| --- | --- | --- |
| `pyproject.toml` | Python 3.11+. Deps: `anthropic`, `docker`, `pydantic`, `pyyaml`, `typer`, `pytest`, `pytest-asyncio` | `pip install -e .` and `pytest` run clean |
| `config.example.yaml` | Workers, budget, timeouts, T, crossover, plateau and stuck thresholds, model id, all set to the defaults in the last section | Loads into `Config` with no edits |
| `docker/sandbox.Dockerfile` | One image for dev and eval sandboxes: Python, Node, git, pytest, jest, non-root user | Both sandbox kinds start from it |
| `tasks/example/task.yaml` | Repo path or URL, base ref, goal text, `install_cmd`, one runner command per suite, `protected_globs` | `evoagent init-task tasks/example` accepts it |

### Orchestrator and state

| File | What it does | Done when |
| --- | --- | --- |
| `config.py` | Pydantic models for `Config` and `TaskSpec`, YAML loaders | Bad YAML fails with the field name in the error |
| `models.py` | Dataclasses only: `Program`, `Job`, `Candidate`, `EvalResult`, `Mode`, `Rung` | Imported by every module; contains no logic |
| `db.py` | `ProgramDB` on SQLite WAL with the schema above: `scored_programs()`, `record()`, `job_started()`, `job_failed()`, child counters, per-test rows, `rescore(drop_tests)` | Rescoring after dropping a flaky test changes every affected score |
| `sealed.py` | `SealedStore` over a separate `sealed.db`: `write(program_id, result)`, `read(ids)` | Only reachable from the files listed in `test_sealed_boundary.py` |
| `snapshots.py` | Run-local git repo: commit a workspace, diff against parent, merge base for crossover, check out into a sandbox | Commit then checkout gives an identical tree |
| `selection.py` | Rank-temperature sampling plus lineage fatigue (Mechanism 1) | Done; tests pass |
| `stagnation.py` | Plateau monitor and the two policies (Mechanism 3) | Done; tests pass |
| `scheduler.py` | Steady-state dispatcher and worker loop (Mechanism 1) | Done; no-barrier simulation passes |
| `select_final.py` | Top 5 by search score, pick by holdout, write a report with both scores and the winner's commit | Picks the holdout leader among finalists in a fixture DB |
| `cli.py` | Typer commands: `init-task` (split and manifest), `run`, `status` (population table, plateau flag, token spend), `select`. Wires the sealed store into the gate and `select_final.py` only | `evoagent run tasks/example` finishes and `evoagent select` prints a winner |

### Workers

| File | What it does | Done when |
| --- | --- | --- |
| `llm/base.py` | `LLMClient` protocol: `complete(system, messages, tools)` returns text, tool calls and token counts | A scripted fake client drives the tests |
| `llm/anthropic_client.py` | Messages API adapter with tool use, backoff on 429 and 5xx, token accounting, prompt caching on the system prompt and job context | One real call round-trips a tool call |
| `sandbox/docker_sandbox.py` | Create from image with CPU and memory limits, copy in and out, network modes (off, registry-only, disconnect mid-run), destroy | A crashed container fails only its own job |
| `sandbox/shell.py` | One long-lived bash process per sandbox. Sentinel-delimited output, exit code, wall time, per-command timeout, head-and-tail truncation | `cd /tmp` then `pwd` returns `/tmp` |
| `agent/tools.py` | Tool schemas: `bash`, `read_file`, `write_file`, `run_visible_tests`, `submit(notes)`. `notes` is required, with fields tried, observed, why, next | Schemas validate against the API |
| `agent/context.py` | First user message: goal, mode directive, where the parent code is checked out, parent score and notes, regression failures, top 3 population summaries | A test asserts no hidden test path or holdout value appears in the output |
| `agent/prompts.py` | Mode directives and rung messages (Mechanism 3) | Done |
| `agent/stuck.py` | Error signatures, idle and oscillation tracking, escalation ladder (Mechanism 3) | Done; tests pass |
| `agent/react.py` | The loop: call LLM, run tools, feed results to `StuckDetector`, append rung messages, stop on submit, step cap or timeout. Writes trajectory JSONL and returns a `Candidate` | The fake client's script solves the toy task |

### Evaluation

| File | What it does | Done when |
| --- | --- | --- |
| `evaluation/splits.py` | One-time split (Mechanism 2), manifest JSON with seed and counts per suite, flaky-test quarantine on the base commit | Same seed gives the same manifest |
| `evaluation/gate_checks.py` | JUnit parsing (skips count as failures), collected-count check, protected-path matching | Done; tests pass |
| `evaluation/gate.py` | The 7-step gate (Mechanism 2) | Done; 5 gate tests pass |
| `evaluation/critic.py` | Integrity audit on new best or a jump of 0.3 or more, with the prompt in Mechanism 2. Parses the JSON verdict and quarantines on `violation` | A fixture diff that hardcodes expected outputs returns `violation` |

### Tests still to write

- `test_sealed_boundary.py` scans the package source and fails if anything other than `cli.py`, `evaluation/gate.py` and `select_final.py` imports `sealed`.
- `test_e2e_toy.py` runs the whole system with 2 workers, the fake LLM and a real Docker sandbox on a tiny repo, then checks that a winner is selected and its holdout score is recorded.

## Build order, defaults and what to measure

Build in five milestones, each ending in a check you can run. Do not start a milestone until the previous one's check passes.

1. **Core loop, offline.** `models.py`, `db.py`, `selection.py`, `stagnation.py`, `scheduler.py`, fake LLM, fake gate. Check: `test_core.py` passes, including the no-barrier simulation.
2. **One real worker.** `docker_sandbox.py`, `shell.py`, `snapshots.py`, `tools.py`, `context.py`, `react.py`, `anthropic_client.py`. Check: with `workers: 1`, the agent submits a solution to the example task.
3. **The gate.** `splits.py`, `gate_checks.py`, `gate.py`, `sealed.py`, `test_sealed_boundary.py`. Check: three cheating fixtures are all caught: one edits an existing test, one deletes a hidden test file, one breaks a regression test.
4. **Parallel and adaptive.** Raise to 4 workers, wire in `stuck.py` and the plateau policy. Check: `evoagent status` shows 4 jobs running at once, and at least one trajectory log shows a DIAGNOSE message.
5. **Final pick and audit.** `critic.py`, `select_final.py`, `cli.py status`. Check: `test_e2e_toy.py` passes and the report lists finalists with search and holdout scores.

### Defaults for `config.example.yaml`

| Setting | Default | Source |
| --- | --- | --- |
| Workers | 4 | Paper: 4 workers scored 71.2 at 24h vs 71.8 for 8 |
| Selection temperature | 0.2 | Paper |
| Crossover probability | 0.15 | Paper |
| Seed population | Equal to worker count | This spec |
| Per-command timeout | 600 s | This spec (paper: 9 hours, for GPU training) |
| Per-job timeout | 45 min | This spec |
| Max steps per trajectory | 60 | This spec |
| Tool output kept per step | 8,000 characters, head and tail | This spec |
| Test split | 60/20/20 below 200 test files, else 80/10/10 | Paper used 80/10/10 on data |
| Plateau window | 3 × workers evaluations, min gain 0.01 | This spec |
| Stuck thresholds | 3 repeated errors, 6 idle actions, 2 oscillations | This spec |
| Finalists read on holdout | 5 | This spec |
| Critic trigger | New best, or a jump of 0.3 or more in one step | This spec |

### Sizing a run

The paper fit a scaling law to its results and derived the best worker count for a fixed budget of C worker-hours:

```latex
N^{*} = \sqrt{\gamma C / \beta}, \qquad t^{*} = C / N^{*}
```

With the paper's fit (γ = 2.631, β = 4.854), 24 worker-hours means 4 workers for 6 hours, 48 means 5 for about 10, and 100 means 7 for about 14. Doubling the budget calls for about 1.4 times the workers, not twice the time. Those constants came from GPU-hours on ML tasks with Gemini 3.0, so treat them as a starting point. The paper found β carried over to a new model while α and γ had to be refit from runs at 1 and 2 workers; do the same with your first runs.

### What to measure from the first run

- **Best search score over time.** It should climb or flatten, never peak and then fall. A peak-and-fall is the paper's signature of inconsistent grading: check for flaky tests or a hidden suite that is too small.
- **Search vs holdout gap among finalists.** Small means the search signal generalizes. A large gap means the hidden suite is too small or something is leaking.
- **Rejections by reason**: regression, short count, critic. A rising share of count or critic rejections means agents are probing the gate.
- **Worker idle time.** Should be near zero. If not, the dispatcher or the gate is blocking.
- **Rewrite vs refine children.** Track how often each beats its parent. If rewrite children do not beat refine children while on a plateau, lower `p_rewrite`.
- **Tokens per scored program.** Your real budget unit, since API cost replaces the paper's GPU-hours.

## Source

Hambardzumyan, Baldwin, Toledo, Hazra, Kuchnik, Josifoski et al., *AIRA2: Overcoming Bottlenecks in AI Research Agents*, FAIR at Meta, UCL and Oxford, arXiv 2603.26499v2, 13 Apr 2026. Sections used: 2 (bottlenecks), 3.1 to 3.4 (design), 4.3 (ablations), 4.4 and Appendix D (scaling law), 4.5 and 4.6 (case studies and integrity audit), Appendix A (evaluation bug), Table 1 (all percentile-rank figures).
