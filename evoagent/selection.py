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
