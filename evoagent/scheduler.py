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
