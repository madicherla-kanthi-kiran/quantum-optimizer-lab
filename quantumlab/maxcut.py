"""MaxCut: mapping a weighted graph to QUBO, and reading cuts back.

For an edge (i, j) with weight w, the cut contribution is
``w * [x_i != x_j] = w * (x_i + x_j - 2 x_i x_j)``. Maximising the cut is
minimising its negation, which gives the QUBO coefficients

    Q[i][i] = -sum_j w_ij        Q[i][j] = 2 * w_ij   (i < j)

under this package's single-count off-diagonal convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .qubo import QuboProblem


@dataclass(frozen=True)
class MaxCutProblem:
    n: int
    # (i, j, weight) with i < j, no duplicates, no self-loops.
    edges: tuple[tuple[int, int, float], ...]

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("graph must have at least one vertex")
        seen = set()
        for i, j, w in self.edges:
            if not math.isfinite(w):
                raise ValueError("edge weights must be finite")
            if not (0 <= i < self.n and 0 <= j < self.n):
                raise ValueError("edge endpoint out of range")
            if i >= j:
                raise ValueError("edges must satisfy i < j (no self-loops)")
            if (i, j) in seen:
                raise ValueError(f"duplicate edge ({i}, {j})")
            seen.add((i, j))

    @classmethod
    def from_edges(cls, n: int, edges) -> "MaxCutProblem":
        normalised = []
        for i, j, w in edges:
            i, j = int(i), int(j)
            if i > j:
                i, j = j, i
            normalised.append((i, j, float(w)))
        return cls(n=int(n), edges=tuple(normalised))


def cut_value(problem: MaxCutProblem, x) -> float:
    """Total weight of edges crossing the partition defined by ``x``."""
    values = tuple(x)
    if len(values) != problem.n:
        raise ValueError(f"assignment length {len(values)} != n={problem.n}")
    for v in values:
        if v not in (0, 1):
            raise ValueError("assignment values must be 0 or 1")
    return sum(w for i, j, w in problem.edges if values[i] != values[j])


def to_qubo(problem: MaxCutProblem) -> QuboProblem:
    """QUBO whose energy equals ``-cut_value`` for every assignment."""
    n = problem.n
    q = [[0.0] * n for _ in range(n)]
    for i, j, w in problem.edges:
        q[i][i] -= w
        q[j][j] -= w
        q[i][j] += 2.0 * w
        q[j][i] += 2.0 * w
    return QuboProblem.from_matrix(q)
