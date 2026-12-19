"""Milestone 1: core loop, offline. Fake LLM agent, fake gate, real SQLite."""
from __future__ import annotations

import asyncio
import json
import random

import pytest

from evoagent.agent.stuck import Rung, StuckDetector, error_signature
from evoagent.db import ProgramDB
from evoagent.models import Candidate, EvalResult, Job, Mode, Program
from evoagent.scheduler import Orchestrator
from evoagent.selection import fatigue_factor, rank_weights, sample_parents
from evoagent.stagnation import BASE, HOT, StagnationMonitor


def prog(pid: str, score: float, children: int = 0, improved: int = 0) -> Program:
    return Program(id=pid, parent_ids=[], mode="draft", status="scored", search_score=score,
                   commit_sha="0" * 40, trajectory_path=f"traj/{pid}.jsonl",
                   children=children, improved_children=improved)


def cand(pid: str) -> Candidate:
    return Candidate(id=pid, workspace=f"/ws/{pid}", commit_sha="0" * 40,
                     trajectory_path=f"traj/{pid}.jsonl", notes="tried, saw, why, next")


# ---------------------------------------------------------------- no-barrier simulation

UNIT = 0.02            # one fast job; slow jobs take 8 units
BUDGET_UNITS = 77      # fast worker can start 77 jobs, each slow worker 10


async def fake_llm_agent(job: Job, wid: int) -> Candidate:
    """Stands in for the LLM-driven ReAct worker: worker 0 is 8x faster than workers 1-3."""
    await asyncio.sleep(UNIT if wid == 0 else 8 * UNIT)
    return cand(f"p{job.id}")


class FakeGate:
    """Grades 10 hidden search tests at random and returns the pass rate."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    async def evaluate(self, c: Candidate) -> EvalResult:
        rows = [("search", f"t{i}", "pass" if self.rng.random() < 0.6 else "fail") for i in range(10)]
        rate = sum(outcome == "pass" for *_, outcome in rows) / len(rows)
        return EvalResult("scored", rate, test_results=rows)


def test_no_barrier_fast_worker_never_waits_on_slow_workers(tmp_path):
    db = ProgramDB(tmp_path / "run.db")
    orch = Orchestrator(db, fake_llm_agent, FakeGate(), workers=4,
                        budget_s=BUDGET_UNITS * UNIT, job_timeout_s=10)
    asyncio.run(orch.run())

    q = db.conn.execute
    done = dict(q("SELECT worker_id, COUNT(*) FROM jobs WHERE state = 'done' GROUP BY worker_id"))
    print(f"\njobs done per worker: {done}")
    assert [done[w] for w in (1, 2, 3)] == [10, 10, 10]
    # A barrier would hold every worker to the slowest one's count.
    assert done[0] >= 6 * 10

    # While worker 1's first job ran, worker 0 kept finishing jobs instead of waiting.
    (first_slow_done,) = q("SELECT MIN(finished_at) FROM jobs WHERE worker_id = 1").fetchone()
    (fast_meanwhile,) = q("SELECT COUNT(*) FROM jobs WHERE worker_id = 0 AND finished_at < ?",
                          (first_slow_done,)).fetchone()
    assert fast_meanwhile >= 6

    # Exactly 4 drafts were issued, all before mutation began.
    modes = [m for (m,) in q("SELECT mode FROM jobs ORDER BY id")]
    assert modes[:4] == ["draft"] * 4 and "draft" not in modes[4:]

    # Every non-draft program was counted once as a child of each of its parents.
    programs = q("SELECT parent_ids, children, improved_children FROM programs").fetchall()
    assert sum(r["children"] for r in programs) == sum(len(json.loads(r["parent_ids"])) for r in programs)
    assert all(r["improved_children"] <= r["children"] for r in programs)
    assert len(programs) == sum(done.values())


# ---------------------------------------------------------------- db.py

def test_db_uses_wal(tmp_path):
    db = ProgramDB(tmp_path / "run.db")
    assert db.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    ProgramDB(tmp_path / "run.db")  # reopening an existing run DB works


def _store(db, job_id, pid, status, score, rows=(), parents=()):
    job = Job(job_id, Mode.REFINE if parents else Mode.DRAFT, list(parents))
    db.job_started(job, wid=0)
    db.record(job, cand(pid), EvalResult(status, score, test_results=list(rows)))


def test_db_record_population_and_child_counters(tmp_path):
    db = ProgramDB(tmp_path / "run.db")
    _store(db, 1, "a", "scored", 0.5)
    a = db.scored_programs()[0]
    _store(db, 2, "better", "scored", 0.8, parents=[a])
    _store(db, 3, "worse", "scored", 0.2, parents=[a])
    _store(db, 4, "broken", "rejected", None, parents=[a])

    pop = db.scored_programs()
    assert [p.id for p in pop] == ["better", "a", "worse"]  # rejected excluded, best first
    a = next(p for p in pop if p.id == "a")
    assert (a.children, a.improved_children) == (3, 1)
    assert pop[0].parent_ids == ["a"] and pop[0].worker_id == 0 and pop[0].finished_at

    with pytest.raises(ValueError):
        _store(db, 5, "leak", "scored", 1.0, rows=[("holdout", "h1", "pass")])
    assert db.conn.execute("SELECT state FROM jobs WHERE id = 5").fetchone()[0] == "running"


def test_db_rescore_after_dropping_flaky_test_changes_every_affected_score(tmp_path):
    db = ProgramDB(tmp_path / "run.db")
    graded = {
        "a": {"t1": "pass", "t2": "pass", "flaky": "fail"},  # 2/3 -> 2/2
        "b": {"t1": "pass", "t2": "fail", "flaky": "pass"},  # 2/3 -> 1/2
        "c": {"t1": "pass", "t2": "pass", "flaky": "pass"},  # 3/3 -> 2/2
    }
    for i, (pid, res) in enumerate(graded.items(), start=1):
        rows = [("search", t, o) for t, o in res.items()] + [("regression", "r1", "pass")]
        _store(db, i, pid, "scored", sum(o == "pass" for o in res.values()) / 3, rows=rows)
    _store(db, 4, "rejected", "rejected", None, rows=[("regression", "r1", "fail")])

    db.rescore(["flaky"])

    scores = dict(db.conn.execute("SELECT id, search_score FROM programs"))
    assert scores == {"a": 1.0, "b": 0.5, "c": 1.0, "rejected": None}
    assert db.conn.execute(
        "SELECT COUNT(*) FROM test_results WHERE test_id = 'flaky'").fetchone()[0] == 0


# ---------------------------------------------------------------- selection.py

def test_rank_weights_match_spec_numbers():
    w = rank_weights(list(range(10)), temperature=0.2)  # index 9 is best
    top = sorted(w, reverse=True)
    assert top[0] == pytest.approx(0.45, abs=0.01)
    assert sum(top[:3]) == pytest.approx(0.87, abs=0.01)
    assert sum(top[5:]) == pytest.approx(0.02, abs=0.01)
    hot = sorted(rank_weights(list(range(10)), temperature=0.6), reverse=True)
    assert hot[0] == pytest.approx(0.24, abs=0.01)
    assert sum(hot[5:]) == pytest.approx(0.18, abs=0.01)
    assert sum(w) == pytest.approx(1.0)


def test_rank_weights_ignore_score_scale_and_reject_empty():
    assert rank_weights([0.1, 0.3, 0.2]) == rank_weights([100, 30000, 2000])
    with pytest.raises(ValueError):
        rank_weights([])


def test_fatigue_factor_halves_per_miss_beyond_limit():
    assert fatigue_factor(4, 0) == 1.0
    assert fatigue_factor(5, 0) == 0.5
    assert fatigue_factor(6, 0) == 0.25
    assert fatigue_factor(10, 6) == 1.0  # 4 misses, still within the limit


def test_sample_parents_distinct_capped_and_deterministic():
    pop = [prog(f"p{i}", i / 10) for i in range(5)]
    pair = sample_parents(pop, 2, 0.2, random.Random(1))
    assert len({p.id for p in pair}) == 2
    assert len(sample_parents(pop[:1], 2, 0.2, random.Random(1))) == 1
    draw = lambda: [p.id for p in sample_parents(pop, 2, 0.2, random.Random(7))]
    assert draw() == draw()


def test_sample_parents_fatigue_cools_a_dead_end_lineage():
    best, other = prog("best", 0.9, children=16), prog("other", 0.1)  # 12 misses past the limit
    rng = random.Random(0)
    picks = [sample_parents([best, other], 1, 0.2, rng)[0].id for _ in range(500)]
    assert picks.count("best") < 25
    rng = random.Random(0)
    picks = [sample_parents([best, other], 1, 0.2, rng, use_fatigue=False)[0].id for _ in range(500)]
    assert picks.count("best") > 450


# ---------------------------------------------------------------- stagnation.py

def test_stagnation_plateau_switches_policy_and_back():
    mon = StagnationMonitor(window=3)
    mon.observe(0.5)
    assert mon.policy() == BASE
    mon.observe(0.505)  # below min_gain, no reset
    mon.observe(None)   # crashed candidates count
    assert not mon.on_plateau
    mon.observe(0.4)
    assert mon.on_plateau and mon.policy() == HOT
    mon.observe(0.52)   # a gain of at least min_gain ends the plateau
    assert mon.policy() == BASE and mon.best == 0.52


# ---------------------------------------------------------------- agent/stuck.py

def test_error_signature_ignores_values_and_picks_last_error():
    a = error_signature("Traceback...\nKeyError: 'user_42' at 0xdeadbeef")
    b = error_signature("KeyError: 'order_7' at 0x00ff")
    assert a == b
    assert a != error_signature("ValueError: 'user_42'")
    assert error_signature("all 12 tests passed") is None
    assert error_signature("TypeError: x\nValueError: y") == error_signature("ValueError: y")


def test_stuck_repeated_error_trips_diagnose():
    d = StuckDetector()
    assert d.observe("KeyError: 'a'", "h1") is None
    assert d.observe("KeyError: 'b'", "h2") is None
    assert d.observe("KeyError: 'c'", "h3") is Rung.DIAGNOSE


def test_stuck_idle_streak_trips_after_six_unchanged_actions():
    d = StuckDetector()
    d.observe("ok", "h")
    results = [d.observe("ok", "h") for _ in range(6)]
    assert results == [None] * 5 + [Rung.DIAGNOSE]


def test_stuck_oscillation_trips_on_second_return():
    d = StuckDetector()
    assert [d.observe("ok", h) for h in ("a", "b", "a", "b")] == [None, None, None, Rung.DIAGNOSE]


def test_stuck_ladder_climbs_to_submit_then_stops_and_tracks_hot_file():
    d = StuckDetector(repeat_limit=1)
    rungs = [d.observe(f"RuntimeError: boom {i}", f"h{i}", edited=["src/a.py"]) for i in range(5)]
    assert rungs == [Rung.DIAGNOSE, Rung.REWRITE, Rung.SUBMIT, None, None]
    d.observe("ok", "h9", edited=["src/b.py"])
    assert d.hot_file() == "src/a.py"
    assert StuckDetector().hot_file() is None
