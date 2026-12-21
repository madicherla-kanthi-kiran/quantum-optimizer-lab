"""QUBO problems: representation, energy, and exact brute-force solving.

Convention used throughout this package
---------------------------------------
A QUBO instance is a symmetric matrix ``Q`` and binary variables
``x[i] in {0, 1}``. The energy is

    E(x) = sum_i Q[i][i] * x[i] + sum_{i<j} Q[i][j] * x[i] * x[j]

That is, each off-diagonal coefficient is counted once. This differs from
the ``x^T Q x`` form, where a symmetric off-diagonal entry is counted
twice; use :func:`from_quadratic_form` to convert such a matrix.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class QuboProblem:
    """A validated QUBO instance."""

    matrix: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        n = len(self.matrix)
        if n == 0:
            raise ValueError("QUBO matrix must not be empty")
        for row in self.matrix:
            if len(row) != n:
                raise ValueError("QUBO matrix must be square")
            for value in row:
                # NaN would slip past the symmetry check below (every
                # comparison with NaN is False) and poison every energy.
                if not math.isfinite(value):
                    raise ValueError("QUBO matrix entries must be finite")
        for i in range(n):
            for j in range(i + 1, n):
                if abs(self.matrix[i][j] - self.matrix[j][i]) > 1e-9:
                    raise ValueError("QUBO matrix must be symmetric")

    @property
    def n(self) -> int:
        return len(self.matrix)

    @classmethod
    def from_matrix(cls, matrix) -> "QuboProblem":
        return cls(tuple(tuple(float(v) for v in row) for row in matrix))


def from_quadratic_form(matrix) -> QuboProblem:
    """Convert an ``x^T Q x`` matrix to this package's convention.

    In ``x^T Q x`` an off-diagonal pair contributes
    ``(Q[i][j] + Q[j][i]) * x[i] * x[j]``; here the coefficient is
    counted once, so that sum becomes the single stored coefficient and
    the energy function is unchanged.
    """
    rows = [[float(v) for v in row] for row in matrix]
    n = len(rows)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        out[i][i] = rows[i][i]
        for j in range(i + 1, n):
            # x^T Q x counts Q[i][j] + Q[j][i]; that sum is the
            # single-count coefficient in our convention.
            out[i][j] = out[j][i] = rows[i][j] + rows[j][i]
    return QuboProblem.from_matrix(out)


def _check_assignment(problem: QuboProblem, x) -> tuple[int, ...]:
    values = tuple(x)
    if len(values) != problem.n:
        raise ValueError(f"assignment length {len(values)} != n={problem.n}")
    for v in values:
        if v not in (0, 1):
            raise ValueError("assignment values must be 0 or 1")
    return tuple(int(v) for v in values)


def energy(problem: QuboProblem, x) -> float:
    """Energy of a binary assignment under the package convention."""
    values = _check_assignment(problem, x)
    q = problem.matrix
    total = 0.0
    for i in range(problem.n):
        if not values[i]:
            continue
        total += q[i][i]
        row = q[i]
        for j in range(i + 1, problem.n):
            if values[j]:
                total += row[j]
    return total


def flip_delta(problem: QuboProblem, x, i: int) -> float:
    """Energy change if variable ``i`` is flipped. O(n).

    This is the workhorse of the annealer: it avoids recomputing the full
    O(n^2) energy for every proposed move.
    """
    values = _check_assignment(problem, x)
    if not 0 <= i < problem.n:
        raise ValueError("index out of range")
    q = problem.matrix
    field = q[i][i]
    row = q[i]
    for j in range(problem.n):
        if j != i and values[j]:
            field += row[j]
    # 0 -> 1 adds the field; 1 -> 0 removes it.
    return -field if values[i] else field


@dataclass(frozen=True)
class Solution:
    assignment: tuple[int, ...]
    energy: float
    method: str


def brute_force(problem: QuboProblem, max_n: int = 24) -> Solution:
    """Exact optimum by enumerating all ``2^n`` assignments.

    Exponential by design — this exists to verify the annealer on small
    instances, not to solve large ones. ``max_n`` guards against an
    accidental multi-hour run.
    """
    if problem.n > max_n:
        raise ValueError(
            f"brute force refused for n={problem.n} > max_n={max_n}; "
            "use simulated annealing instead"
        )
    best_x: tuple[int, ...] | None = None
    best_e = float("inf")
    for bits in itertools.product((0, 1), repeat=problem.n):
        e = energy(problem, bits)
        if e < best_e:
            best_e = e
            best_x = bits
    assert best_x is not None  # n >= 1, so the loop always runs
    return Solution(assignment=best_x, energy=best_e, method="brute-force")
