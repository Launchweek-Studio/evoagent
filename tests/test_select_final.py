"""select_final.py: top-5 finalists by search score, winner by holdout score."""
from __future__ import annotations

from evoagent.db import ProgramDB
from evoagent.evaluation.gate_checks import SuiteResult
from evoagent.models import Candidate, EvalResult, Job, Mode
from evoagent.sealed import SealedStore
from evoagent.select_final import render_report, select_final


class CountingSealed(SealedStore):
    def __init__(self, path):
        super().__init__(path)
        self.asked: list[str] = []

    def read(self, ids):
        ids = list(ids)
        self.asked += ids
        return super().read(ids)


def fixture(tmp_path, rows):
    """rows: (id, status, search, holdout, critic verdict)."""
    db, sealed = ProgramDB(tmp_path / "run.db"), CountingSealed(tmp_path / "sealed.db")
    for i, (pid, status, search, holdout, verdict) in enumerate(rows, start=1):
        job = Job(i, Mode.DRAFT)
        db.job_started(job, 0)
        db.record(job, Candidate(id=pid, workspace="", commit_sha=f"{i:040x}", trajectory_path=""),
                  EvalResult(status, search, critic_verdict=verdict))
        if holdout is not None:
            sealed.write(pid, SuiteResult(10, round(holdout * 10)))
    return db, sealed


ROWS = [
    ("p1", "scored", 0.9, 0.6, None),
    ("p2", "scored", 0.9, 0.8, "clean"),        # ties p1 on search; wins on holdout
    ("p3", "scored", 0.8, 0.8, None),           # ties p2 on holdout; loses on search
    ("p4", "scored", 0.7, 1.0, "suspicious"),   # best holdout among finalists, needs sign-off
    ("p5", "scored", 0.6, 0.5, None),
    ("p6", "scored", 0.5, 1.0, None),           # 6th by search: never read, never picked
    ("v1", "scored", 0.95, 1.0, "violation"),   # excluded even if left scored
    ("q1", "quarantined", None, 1.0, "violation"),
    ("r1", "rejected", None, None, None),
]


def test_the_holdout_leader_among_the_top_five_wins_with_search_as_tie_break(tmp_path):
    db, sealed = fixture(tmp_path, ROWS)
    sel = select_final(db, sealed)
    assert [f.program.id for f in sel.finalists] == ["p1", "p2", "p3", "p4", "p5"]
    assert sel.winner.program.id == "p2" and sel.winner.holdout == 0.8
    assert sorted(sealed.asked) == ["p1", "p2", "p3", "p4", "p5"]   # holdout read for finalists only
    assert [f.eligible for f in sel.finalists] == [True, True, True, False, True]

    approved = select_final(db, sealed, approved=["p4"])
    assert approved.winner.program.id == "p4" and approved.winner.holdout == 1.0


def test_the_report_lists_finalists_with_both_scores_and_the_winning_commit(tmp_path):
    db, sealed = fixture(tmp_path, ROWS)
    report = render_report(select_final(db, sealed), "example")
    assert f"Winner: `p2` at commit `{2:040x}`" in report
    assert "Search score 0.9000, holdout score 0.8000" in report
    assert "| 4 | `p4` | draft | 0.7000 | 1.0000 |" in report and "needs sign-off" in report
    assert "`p2` (winner)" in report
    assert "p6" not in report and "v1" not in report and "q1" not in report


def test_no_winner_when_no_finalist_is_eligible(tmp_path):
    db, sealed = fixture(tmp_path, [("s1", "scored", 0.9, 0.9, "suspicious"), ("n1", "scored", 0.8, None, None)])
    sel = select_final(db, sealed)
    assert sel.winner is None and "No finalist can be picked." in render_report(sel)
    assert [f.note for f in sel.finalists] == ["critic: suspicious, needs sign-off (--approve)", "no holdout result"]
