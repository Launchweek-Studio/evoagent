"""Sealed holdout store: a SQLite file separate from the program DB.

Only the gate writes it and only select_final.py reads it (tests/test_sealed_boundary.py
fails the build if anything else imports this module).
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path

from .evaluation.gate_checks import SuiteResult

SCHEMA = """
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS holdout (
  program_id TEXT PRIMARY KEY,
  collected  INTEGER NOT NULL,
  passed     INTEGER NOT NULL,
  failed_ids TEXT NOT NULL,       -- JSON array
  outcomes   TEXT NOT NULL,       -- JSON array of [test_id, outcome]
  written_at REAL NOT NULL
);
"""


class SealedStore:
    def __init__(self, path: str | Path):
        self.conn = sqlite3.connect(path)
        self.conn.executescript(SCHEMA)

    def write(self, program_id: str, result: SuiteResult) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO holdout VALUES (?, ?, ?, ?, ?, ?)",
                (program_id, result.collected, result.passed, json.dumps(result.failed_ids),
                 json.dumps(result.outcomes), time.time()))

    def read(self, ids: Iterable[str]) -> dict[str, SuiteResult]:
        ids = list(ids)
        rows = self.conn.execute(
            f"SELECT program_id, collected, passed, failed_ids, outcomes FROM holdout "
            f"WHERE program_id IN ({','.join('?' * len(ids))})", ids)
        return {pid: SuiteResult(c, p, json.loads(f), [tuple(o) for o in json.loads(o)])
                for pid, c, p, f, o in rows}
