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
