"""Grover search on the exact statevector simulator.

The oracle flips the phase of marked basis states; the diffuser reflects
amplitudes about their mean. Both are applied directly to the amplitude
list, which is exact but costs O(2^n) per iteration — the quadratic
speedup is a statement about oracle queries, not about this classical
simulation of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .statevector import Statevector


@dataclass(frozen=True)
class GroverResult:
    n_qubits: int
    marked: tuple[int, ...]
    iterations: int
    probabilities: tuple[float, ...]
    success_probability: float
    most_likely: int


def optimal_iterations(n_qubits: int, n_marked: int) -> int:
    """Standard Grover iteration count, rounded to the nearest integer."""
    if n_marked < 1:
        raise ValueError("need at least one marked state")
    total = 1 << n_qubits
    if n_marked > total:
        raise ValueError("more marked states than basis states")
    if n_marked == total:
        return 0
    # Exact form: after k iterations the success probability is
    # sin^2((2k+1) * theta) with sin(theta) = sqrt(M/N). Pick k that
    # puts (2k+1)*theta closest to pi/2. The common pi/4*sqrt(N/M)
    # approximation overshoots when M/N is not small.
    theta = math.asin(math.sqrt(n_marked / total))
    return max(0, round(math.pi / (4.0 * theta) - 0.5))


def grover(
    n_qubits: int,
    marked,
    iterations: int | None = None,
) -> GroverResult:
    marked_tuple = tuple(sorted({int(m) for m in marked}))
    if not marked_tuple:
        raise ValueError("marked must not be empty")
    total = 1 << n_qubits
    for m in marked_tuple:
        if not 0 <= m < total:
            raise ValueError(f"marked state {m} out of range for {n_qubits} qubits")
    if iterations is None:
        iterations = optimal_iterations(n_qubits, len(marked_tuple))
    if iterations < 0:
        raise ValueError("iterations must be >= 0")

    state = Statevector.uniform(n_qubits)
    marked_set = set(marked_tuple)
    for _ in range(iterations):
        # Oracle: phase-flip marked amplitudes.
        for m in marked_tuple:
            state.amplitudes[m] = -state.amplitudes[m]
        # Diffuser: reflect about the mean amplitude.
        mean = sum(state.amplitudes) / total
        state.amplitudes = [2.0 * mean - a for a in state.amplitudes]

    probabilities = tuple(state.probabilities())
    success = sum(probabilities[m] for m in marked_set)
    most_likely = max(range(total), key=lambda i: probabilities[i])
    return GroverResult(
        n_qubits=n_qubits,
        marked=marked_tuple,
        iterations=iterations,
        probabilities=probabilities,
        success_probability=success,
        most_likely=most_likely,
    )
