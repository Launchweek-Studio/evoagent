"""Program database: one SQLite file in WAL mode, written only by the orchestrator's thread."""
from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path

from .models import Candidate, EvalResult, Job, Program

# SPEC.md schema verbatim, plus IF NOT EXISTS so a run DB can be reopened.
SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS programs (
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
CREATE INDEX IF NOT EXISTS programs_by_score ON programs(status, search_score DESC);

CREATE TABLE IF NOT EXISTS test_results (
  program_id TEXT NOT NULL REFERENCES programs(id),
  suite      TEXT NOT NULL,          -- regression | search (never holdout)
  test_id    TEXT NOT NULL,
  outcome    TEXT NOT NULL,          -- pass | fail | error | skip
  PRIMARY KEY (program_id, suite, test_id)
);

CREATE TABLE IF NOT EXISTS jobs (
  id          INTEGER PRIMARY KEY,
  mode        TEXT NOT NULL,
  parent_ids  TEXT NOT NULL,
  worker_id   INTEGER,
  state       TEXT NOT NULL,         -- running | done | failed
  started_at  REAL,
  finished_at REAL,
  error       TEXT
);
"""


class ProgramDB:
    def __init__(self, path: str | Path):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def scored_programs(self) -> list[Program]:
        """The selector's population: excludes rejected, error and quarantined."""
        rows = self.conn.execute(
            "SELECT * FROM programs WHERE status = 'scored' ORDER BY search_score DESC, id")
        return [self._program(r) for r in rows]

    def get(self, program_id: str) -> Program | None:
        row = self.conn.execute("SELECT * FROM programs WHERE id = ?", (program_id,)).fetchone()
        return self._program(row) if row else None

    @staticmethod
    def _program(row: sqlite3.Row) -> Program:
        return Program(**{**dict(row), "parent_ids": json.loads(row["parent_ids"])})

    def regression_failures(self, parent_id: str) -> list[str]:
        """Failing regression tests of the parent's most recently rejected child."""
        row = self.conn.execute(
            "SELECT id FROM programs WHERE status = 'rejected' AND EXISTS "
            "(SELECT 1 FROM json_each(programs.parent_ids) WHERE value = ?) "
            "ORDER BY finished_at DESC LIMIT 1", (parent_id,)).fetchone()
        if row is None:
            return []
        return [r[0] for r in self.conn.execute(
            "SELECT test_id FROM test_results WHERE program_id = ? AND suite = 'regression' "
            "AND outcome != 'pass' ORDER BY test_id", (row[0],))]

    def job_started(self, job: Job, wid: int) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO jobs (id, mode, parent_ids, worker_id, state, started_at) "
                "VALUES (?, ?, ?, ?, 'running', ?)",
                (job.id, job.mode.value, json.dumps([p.id for p in job.parents]), wid, time.time()))

    def job_failed(self, job: Job, error: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE jobs SET state = 'failed', finished_at = ?, error = ? WHERE id = ?",
                (time.time(), error, job.id))

    def record(self, job: Job, cand: Candidate, result: EvalResult) -> None:
        """Store the program, its per-test rows and its parents' child counters in one transaction."""
        if any(suite == "holdout" for suite, _, _ in result.test_results):
            raise ValueError("holdout results belong in the sealed store, never the program DB")
        parent_ids = [p.id for p in job.parents]
        worker_id, started_at = self.conn.execute(
            "SELECT worker_id, started_at FROM jobs WHERE id = ?", (job.id,)).fetchone()
        now = time.time()
        with self.conn:
            self.conn.execute(
                "INSERT INTO programs (id, parent_ids, mode, status, search_score, reject_reason, "
                "notes, hot_file, commit_sha, trajectory_path, critic_verdict, worker_id, started_at, "
                "finished_at, tokens_in, tokens_out) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (cand.id, json.dumps(parent_ids), job.mode.value, result.status, result.search_score,
                 result.reason, cand.notes, cand.hot_file, cand.commit_sha, cand.trajectory_path,
                 result.critic_verdict, worker_id, started_at, now, cand.tokens_in, cand.tokens_out))
            # Regression failures the gate reports go back to later agents via the context.
            graded = {(suite, test) for suite, test, _ in result.test_results}
            self.conn.executemany(
                "INSERT INTO test_results (program_id, suite, test_id, outcome) VALUES (?, ?, ?, ?)",
                [(cand.id, *row) for row in result.test_results]
                + [(cand.id, "regression", t, "fail") for t in dict.fromkeys(result.visible_failures)
                   if ("regression", t) not in graded])
            # A rejected child has no score, so the comparison is NULL and counts as not improved.
            self.conn.executemany(
                "UPDATE programs SET children = children + 1, improved_children = improved_children "
                "+ (CASE WHEN ? > search_score THEN 1 ELSE 0 END) WHERE id = ?",
                [(result.search_score, pid) for pid in parent_ids])
            self.conn.execute(
                "UPDATE jobs SET state = 'done', finished_at = ? WHERE id = ?", (now, job.id))

    def rescore(self, drop_tests: Iterable[str]) -> None:
        """Drop flaky hidden search tests and recompute every graded program's score from
        its remaining per-test rows, so all candidates stay graded on the same set."""
        drop = list(drop_tests)
        with self.conn:
            self.conn.execute(
                f"DELETE FROM test_results WHERE suite = 'search' "
                f"AND test_id IN ({','.join('?' * len(drop))})", drop)
            self.conn.execute(
                "UPDATE programs SET search_score = (SELECT AVG(outcome = 'pass') FROM test_results t "
                "WHERE t.program_id = programs.id AND t.suite = 'search') "
                "WHERE search_score IS NOT NULL "
                "AND id IN (SELECT program_id FROM test_results WHERE suite = 'search')")
