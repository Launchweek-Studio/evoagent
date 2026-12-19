"""Final pick (SPEC.md Rule 3): top K by search score, winner by holdout score.

Finalists are the top K scored programs by search score, quarantined ones and critic
violations excluded. The winner is the finalist with the highest holdout score, ties broken
on search score. A finalist the critic called `suspicious` cannot win without sign-off
(`approved`). Reading the holdout for only K finalists keeps it from becoming a second
search set. This and cli.py are the only modules that open the sealed store.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .db import ProgramDB
from .models import Program
from .sealed import SealedStore


@dataclass
class Finalist:
    program: Program
    holdout: float | None   # pass rate on the holdout suite; None if never sealed
    eligible: bool          # may be picked
    note: str = ""


@dataclass
class Selection:
    finalists: list[Finalist]
    winner: Finalist | None


def select_final(db: ProgramDB, sealed: SealedStore, k: int = 5,
                 approved: Iterable[str] = ()) -> Selection:
    approved = set(approved)
    top = [p for p in db.scored_programs() if p.critic_verdict != "violation"][:k]
    holdout = sealed.read(p.id for p in top)
    finalists = []
    for p in top:
        h = holdout[p.id].pass_rate if p.id in holdout else None
        if h is None:
            finalists.append(Finalist(p, None, False, "no holdout result"))
        elif p.critic_verdict == "suspicious" and p.id not in approved:
            finalists.append(Finalist(p, h, False, "critic: suspicious, needs sign-off (--approve)"))
        else:
            note = "critic: suspicious, approved" if p.critic_verdict == "suspicious" else ""
            finalists.append(Finalist(p, h, True, note))
    eligible = [f for f in finalists if f.eligible]
    winner = max(eligible, key=lambda f: (f.holdout, f.program.search_score), default=None)
    return Selection(finalists, winner)


def render_report(sel: Selection, task_name: str = "") -> str:
    lines = [f"# Final pick{f': {task_name}' if task_name else ''}", ""]
    if sel.winner:
        w = sel.winner.program
        lines += [f"Winner: `{w.id}` at commit `{w.commit_sha}`",
                  f"Search score {w.search_score:.4f}, holdout score {sel.winner.holdout:.4f}", ""]
    else:
        lines += ["No finalist can be picked.", ""]
    lines += ["| Rank | Program | Mode | Search | Holdout | Commit | Note |",
              "| ---: | --- | --- | ---: | ---: | --- | --- |"]
    for i, f in enumerate(sel.finalists, start=1):
        p = f.program
        holdout = "n/a" if f.holdout is None else f"{f.holdout:.4f}"
        mark = " (winner)" if sel.winner is f else ""
        lines.append(f"| {i} | `{p.id}`{mark} | {p.mode} | {p.search_score:.4f} | {holdout} | "
                     f"`{p.commit_sha[:12]}` | {f.note} |")
    return "\n".join(lines) + "\n"


def write_report(sel: Selection, path: str | Path, task_name: str = "") -> str:
    text = render_report(sel, task_name)
    Path(path).write_text(text)
    return text
