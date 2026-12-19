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
