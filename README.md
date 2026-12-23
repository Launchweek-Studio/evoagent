# evoagent

An agent search runtime for coding tasks, built from the AIRA2 paper's three ideas (see
[`SPEC.md`](SPEC.md)): many LLM agents work in parallel without waiting on each other, a grader they cannot
see or influence scores their work, and each agent is one ReAct loop that decides its own next
step. The search keeps a population of candidate solutions, mutates and recombines the
promising ones, and finally picks a winner on tests that never influenced the search.

> **Experimental.** It works end to end, but it has not yet been shown that several workers beat
> one. It has only had a few small runs with the real Claude, on the bundled toy task, which a
> single worker solves on its first attempt. Running it costs money on your Anthropic account.

This is an independent implementation, not affiliated with the authors of
[AIRA2](https://arxiv.org/abs/2603.26499).

## How it works

```mermaid
flowchart LR
    subgraph ORCH["Orchestrator (one asyncio process)"]
        DISP["Dispatcher: steady state, no barrier"] --- SEL["Rank-temperature selection<br/>+ plateau policy"]
    end
    subgraph WORKER["Worker x N (one sandbox each)"]
        REACT["ReAct loop + stuck detector"] <--> SHELL["Docker sandbox<br/>stateful bash, visible tests"]
    end
    subgraph GATE["Evaluation gate (fresh sandbox)"]
        G["protected paths restored -> install (registry-only)<br/>-> network cut -> regression -> search -> holdout"]
    end
    DISP -->|job: mode + parents| REACT
    REACT -->|submit| G
    G -->|search score| DB[("Program DB")]
    G -->|holdout score| SEALED[("sealed.db")]
    DB --> CRITIC["Integrity critic<br/>(veto only)"]
    DB --> SEL
    DB --> PICK["select: top 5 by search,<br/>winner by holdout"]
    SEALED --> PICK
```

- **Parallel, no barrier.** Each worker asks for a job the moment it is free. Its parent is
  sampled right then, by rank with temperature, from the freshest scores. Until the
  population holds N programs, jobs are drafts. After that, 15% are crossovers of two
  parents and the rest refine one parent. A slow job never holds up a fast one.
- **Hidden consistent evaluation.** The behaviour tests are split once, by seed, into
  *visible* tests (the agent sees them), a hidden *search* suite (its pass rate is the
  fitness) and a hidden *holdout* suite (written only to `sealed.db`, read only by
  `select`). The repository's own tests are a regression gate: a candidate that breaks any
  of them is rejected.
- **The gate.** Each candidate is graded in a fresh container:
  - Protected paths (existing tests, conftest.py, interpreter startup files, CI and runner
    config) are restored from the base, and again after `install_cmd`.
  - `install_cmd` gets a registry-only network: pypi and npm only, through a proxy. The
    network is then cut.
  - Each suite runs in a restarted container with only its own hidden tests and a fresh
    report directory. The collected test ids must match the manifest exactly.
  - Only test names the manifest already knows ever reach an agent.
- **Adaptive.** Inside a trajectory, the stuck detector moves the agent up a ladder:
  DIAGNOSE (stop editing, find the root cause), then REWRITE (rewrite the most-edited
  module), then SUBMIT. It fires on repeated errors, idle streaks, or repeating an edit and
  its undo. Undoing an idea that did not work does not count by itself. Across the
  population, a plateau switches the dispatcher to a hotter policy: wider parent
  sampling, more crossover, and rewrite jobs.
- **Integrity critic.** Whenever a score reaches the best so far (ties included) or jumps 0.3
  or more over its parent, an LLM reviews the program's whole diff against the task's
  starting code, the task's goal, the agent's actions and the gate's flags. `violation`
  quarantines the program. `suspicious` keeps it as a parent but out of the automatic final pick, and so
  does a diff too long to show whole or an audit that fails. The critic never adds score.
- **Final pick.** `select` takes the top 5 by search score (no quarantined or violation
  programs) and picks the best holdout score, ties broken on search score.

## Setup

You need Python 3.11+, Docker and git. On macOS without Docker Desktop, use Colima:

```bash
brew install colima docker
```

```bash
colima start
```

Build the sandbox image (Python, Node, git, pytest, jest, a non-root `agent` user):

```bash
docker build -f docker/sandbox.Dockerfile -t evoagent-sandbox:latest docker
```

Install the package:

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
```

Activate it, so the `evoagent` command is found (do this again in each new terminal):

```bash
source .venv/bin/activate
```

The workers and the critic call Claude (`claude-opus-5-5` by default). Credentials come from
`ANTHROPIC_API_KEY`, or from an `ant auth login` profile (on macOS, install `ant` with
`brew install anthropics/tap/ant`).

## Commands

| Command | What it does |
| --- | --- |
| `evoagent init-task <task_dir>` | Splits `behaviour_tests/` by `split_seed` and writes `split/visible`, `split/hidden` and `split/manifest.json`. Runs the regression suite 3 times on the base to quarantine flaky tests. Refuses a regression suite that fails on the base. |
| `evoagent run <task_dir> [--workers N] [--budget S] [--spend-limit USD] [--run-dir D] [--config C]` | Checks the sandbox image and model access, then runs the search until the time budget or the spending limit is used up. Writes everything to a run directory (default `runs/<task>-<time>`): `programs.db`, `sealed.db`, `snapshots.git` (one commit per candidate), `trajectories/*.jsonl`, `audits.jsonl`. |
| `evoagent status <run_dir>` | Shows running jobs, the population table (best first, with critic verdicts), the plateau flag and current policy, rejections by reason, tokens, and dollars spent against the limit. It never opens `sealed.db`. |
| `evoagent select <run_dir> [--approve ID] [--finalists K]` | Picks the winner and writes `report.md`: finalists with search and holdout scores, plus the winning commit. `--approve` signs off a finalist the critic called suspicious. |

Example on the bundled toy task, a text-statistics library with real bugs:

```bash
evoagent init-task tasks/example
```

```bash
evoagent run tasks/example --workers 4 --budget 3600
```

```bash
evoagent status runs/example-20261130-101500
```

```bash
evoagent select runs/example-20261130-101500
```

To inspect a candidate, check its commit out of the run's snapshot repo:

```bash
git --git-dir runs/example-20261130-101500/snapshots.git show <commit>
```

## Spending limit

Each run has a spending limit: `spend_limit_usd` in the config, or `--spend-limit`. The default
is $10; `spend_limit_usd: null` turns it off. It covers the workers and the critic, priced from
the token counts Claude reports and the list prices in `evoagent/llm/anthropic_client.py`.

- **Close to the limit,** no new attempt starts once another round of them, at the average cost
  so far, would probably pass it. The running ones finish.
- **When about four average calls per worker are left,** each running attempt is told once to
  finish or undo what it is doing and submit. The same happens in the last fifth of its time.
- **At the limit,** a running attempt stops before its next call to Claude and is graded as it
  stands.

It is not exact. Each worker can go over by about one call and one audit, which matters most when
the limit is small and the workers are many. Calls that are cut off at an attempt's deadline, or
retried after a timeout, may be billed but report no usage, so they are not counted. Some refused
calls are counted although Anthropic does not charge for them. The prepaid balance on your
Anthropic account is the hard cap: keep it small and auto-reload off.

## Writing a task

A task is a directory holding a `task.yaml` (see `tasks/example/task.yaml`):

- `repo`: the starting code. `base_ref` picks a git ref when `repo` is a checkout.
- `goal`: what the agents must achieve. Describe the behaviour broadly: the hidden tests
  check it.
- `behaviour_tests_dir`: one behaviour per file. `init-task` splits them.
- `split_seed`, `visible_tests_dir`, `hidden_dir`, `manifest`: where the split goes.
- `install_cmd`: optional. It runs on the registry-only network before grading.
- `runner`: one evaluator-owned command per suite. The graded suites must use
  `-c /eval/pytest.ini` and write JUnit to `/eval/out/<suite>.xml`.
- `protected_globs`: gitignore-style paths restored from the base before grading.

Settings live in `config.example.yaml`: workers, time budget, spending limit, timeouts, selection temperature,
crossover rate, plateau window, stuck thresholds, split ratios, model, effort, and sandbox
limits.

## Security model and known limits

The gate defends against a candidate that edits or adds tests or config, deletes or breaks
hidden tests, forges reports from an earlier suite (planted files, read-only directories,
pid-hoarding daemons), rewrites hidden tests while they are collected, plants files at
install time, or leaks hidden test text through failure names. `tests/test_gate.py` has an
attack test for each. Each of those tests was checked by mutation: disabling the defense
makes it fail.

Known limits:
- Candidate code runs inside each suite's pytest process, so a deliberate forger can still
  fake that suite's report. The integrity critic is the backstop.
- On macOS, two files whose names differ only in case cannot be copied back from a container
  faithfully.

## Development

```bash
.venv/bin/pytest
```

- Tests that need Docker skip themselves when no daemon or image is available.
- Live Claude calls are opt-in: set `EVOAGENT_LIVE=1`, plus credentials.
- `tests/test_e2e_toy.py` runs the whole system: `init-task`, a 4-worker run with a scripted
  model in real sandboxes (one trajectory trips DIAGNOSE), `status` and `select`.

Layout:

```text
evoagent/
  scheduler.py selection.py stagnation.py   dispatcher, parent sampling, plateau monitor (verbatim from SPEC.md)
  models.py db.py sealed.py snapshots.py     data shapes, program DB (SQLite WAL), sealed holdout store, git snapshots
  config.py cli.py select_final.py           config/task models, the CLI, the final pick
  agent/      react.py tools.py context.py prompts.py stuck.py
  llm/        base.py anthropic_client.py
  sandbox/    docker_sandbox.py shell.py
  evaluation/ splits.py gate.py gate_checks.py critic.py
tasks/example/   the toy task: repo, behaviour tests, generated split
docker/          the sandbox image
```

## License

[MIT](LICENSE), Copyright (c) 2026 Launchweek Studio LLC.
