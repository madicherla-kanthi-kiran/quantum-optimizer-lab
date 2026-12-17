"""Simulated annealing for QUBO instances.

Single-bit-flip Metropolis moves with a geometric temperature schedule.
Each proposal costs O(n) via :func:`quantumlab.qubo.flip_delta`, so a
sweep (n proposals) is O(n^2) for a dense matrix. Sparse instances still
pay the dense cost — see docs/FAILURE_MODES.md.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .qubo import QuboProblem, Solution, energy, flip_delta


@dataclass(frozen=True)
class AnnealResult:
    solution: Solution
    restarts: int
    sweeps_per_restart: int
    proposals: int
    accepted: int


def _anneal_once(problem, rng, sweeps, t_start, t_end):
    n = problem.n
    x = [rng.randint(0, 1) for _ in range(n)]
    current = energy(problem, x)
    best_x = list(x)
    best_e = current
    accepted = 0

    if sweeps == 1:
        temperatures = [t_end]
    else:
        ratio = (t_end / t_start) ** (1.0 / (sweeps - 1))
        temperatures = [t_start * (ratio**s) for s in range(sweeps)]

    for temp in temperatures:
        order = list(range(n))
        rng.shuffle(order)
        for i in order:
            delta = flip_delta(problem, x, i)
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                x[i] = 1 - x[i]
                current += delta
                accepted += 1
                if current < best_e:
                    best_e = current
                    best_x = list(x)
    return best_x, best_e, accepted


def simulated_annealing(
    problem: QuboProblem,
    *,
    sweeps: int = 200,
    restarts: int = 8,
    t_start: float = 2.0,
    t_end: float = 0.01,
    seed: int | None = None,
) -> AnnealResult:
    """Minimise a QUBO by simulated annealing.

    Parameters are deliberately exposed rather than auto-tuned: the right
    temperature scale depends on the coefficient magnitudes in ``Q``, and
    pretending otherwise hides failures. If your coefficients are around
    100, ``t_start=2.0`` is effectively a greedy descent.
    """
    if sweeps < 1:
        raise ValueError("sweeps must be >= 1")
    if restarts < 1:
        raise ValueError("restarts must be >= 1")
    if t_start <= 0 or t_end <= 0:
        raise ValueError("temperatures must be positive")
    if t_end > t_start:
        raise ValueError("t_end must not exceed t_start")

    rng = random.Random(seed)
    best_x: list[int] | None = None
    best_e = float("inf")
    accepted = 0
    for _ in range(restarts):
        x, e, acc = _anneal_once(problem, rng, sweeps, t_start, t_end)
        accepted += acc
        if e < best_e:
            best_e = e
            best_x = x
    assert best_x is not None
    # Recompute once at the end: incremental delta tracking can drift by
    # floating-point error over many accepted moves.
    final_energy = energy(problem, best_x)
    return AnnealResult(
        solution=Solution(
            assignment=tuple(best_x),
            energy=final_energy,
            method="simulated-annealing",
        ),
        restarts=restarts,
        sweeps_per_restart=sweeps,
        proposals=restarts * sweeps * problem.n,
        accepted=accepted,
    )
