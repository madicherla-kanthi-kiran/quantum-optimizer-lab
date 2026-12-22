"""Quantum Approximate Optimisation Algorithm (QAOA) for QUBO instances.

QAOA alternates two unitaries for ``p`` layers:

* a *cost* unitary ``exp(-i * gamma * E(x))`` that phase-rotates each
  basis state by its QUBO energy, and
* a *mixer* unitary ``exp(-i * beta * X)`` applied to every qubit.

Starting from the uniform superposition, the angles ``(gamma, beta)``
are tuned classically to minimise the exact expected energy
``sum_x |amplitude_x|^2 * E(x)``.  This module evaluates that
expectation exactly on the statevector simulator and optimises the
angles with the same deterministic coordinate grid sweep the toy VQE
uses.  It is a classical simulation: every evaluation touches all
``2^n`` amplitudes, so the qubit count is capped well below the
statevector limit and nothing here demonstrates a quantum speedup.
What it does demonstrate — verifiably, against brute force — is the
algorithm's mathematics: at good angles the output distribution
concentrates on low-energy assignments.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

from .qubo import QuboProblem, energy
from .statevector import Statevector

# Each expectation enumerates all 2^n assignments and their energies;
# 16 qubits is 65,536 assignments, already slow in pure Python when the
# optimiser needs hundreds of evaluations.
MAX_QAOA_QUBITS = 16


@dataclass(frozen=True)
class QaoaResult:
    gammas: tuple[float, ...]
    betas: tuple[float, ...]
    expected_energy: float
    most_likely_assignment: tuple[int, ...]
    most_likely_probability: float
    probabilities: tuple[float, ...]
    evaluations: int
    history: tuple[float, ...]


def _check_problem(problem: QuboProblem) -> None:
    if problem.n > MAX_QAOA_QUBITS:
        raise ValueError(
            f"QAOA simulation refused for n={problem.n} > "
            f"{MAX_QAOA_QUBITS}; exact expectation enumerates 2^n "
            "assignments — use simulated annealing instead"
        )


def _check_angles(gammas, betas) -> tuple[tuple[float, ...], tuple[float, ...]]:
    gammas = tuple(float(g) for g in gammas)
    betas = tuple(float(b) for b in betas)
    if len(gammas) != len(betas):
        raise ValueError("gammas and betas must have the same length (layers)")
    for angle in gammas + betas:
        if not math.isfinite(angle):
            raise ValueError("QAOA angles must be finite")
    return gammas, betas


def _assignment(index: int, n: int) -> tuple[int, ...]:
    # Qubit 0 is the most significant bit, matching Statevector.
    return tuple((index >> (n - 1 - i)) & 1 for i in range(n))


def _all_energies(problem: QuboProblem) -> list[float]:
    return [
        energy(problem, _assignment(index, problem.n))
        for index in range(1 << problem.n)
    ]


def _mixer_gate(beta: float):
    """exp(-i * beta * X) = cos(beta) I - i sin(beta) X."""
    c = math.cos(beta)
    s = -1j * math.sin(beta)
    return ((c, s), (s, c))


def _state(
    problem: QuboProblem,
    energies: list[float],
    gammas: tuple[float, ...],
    betas: tuple[float, ...],
) -> Statevector:
    state = Statevector.uniform(problem.n)
    for gamma, beta in zip(gammas, betas):
        # Cost unitary: diagonal phase exp(-i * gamma * E(x)).
        state.amplitudes = [
            amp * cmath.exp(-1j * gamma * e)
            for amp, e in zip(state.amplitudes, energies)
        ]
        gate = _mixer_gate(beta)
        for qubit in range(problem.n):
            state.apply_single(gate, qubit)
    return state


def qaoa_state(problem: QuboProblem, gammas, betas) -> Statevector:
    """Exact QAOA output state for the given layer angles.

    Empty angle sequences give the uniform superposition (p = 0).
    """
    _check_problem(problem)
    gammas, betas = _check_angles(gammas, betas)
    return _state(problem, _all_energies(problem), gammas, betas)


def qaoa_expected_energy(problem: QuboProblem, gammas, betas) -> float:
    """Exact expected QUBO energy of the QAOA output distribution."""
    _check_problem(problem)
    gammas, betas = _check_angles(gammas, betas)
    energies = _all_energies(problem)
    state = _state(problem, energies, gammas, betas)
    return sum(p * e for p, e in zip(state.probabilities(), energies))


def optimize_qaoa(
    problem: QuboProblem,
    *,
    layers: int = 1,
    rounds: int = 6,
    grid_points: int = 25,
) -> QaoaResult:
    """Tune QAOA angles by deterministic coordinate grid sweep.

    Round 0 scans each angle over a wide window (gamma ±pi, beta
    ±pi/2 around the 0.5 starting point); later rounds halve the
    window around the current best, mirroring ``vqe.sweep``.  The
    result is reproducible and inspectable, but it is a local search:
    deeper circuits have more local minima, and a good expected energy
    is not a guarantee that the most likely assignment is optimal —
    compare against ``brute_force`` when n allows it.
    """
    _check_problem(problem)
    if layers < 1:
        raise ValueError("layers must be >= 1")
    if rounds < 1 or grid_points < 3:
        raise ValueError("rounds >= 1 and grid_points >= 3 required")

    energies = _all_energies(problem)
    evaluations = 0

    def evaluate(gammas, betas) -> float:
        nonlocal evaluations
        evaluations += 1
        state = _state(problem, energies, gammas, betas)
        return sum(p * e for p, e in zip(state.probabilities(), energies))

    gammas = [0.5] * layers
    betas = [0.5] * layers
    best = evaluate(gammas, betas)
    history = [best]
    gamma_window = math.pi
    beta_window = math.pi / 2.0
    for _round in range(rounds):
        for angles, window in ((gammas, gamma_window), (betas, beta_window)):
            for i in range(layers):
                centre = angles[i]
                for k in range(grid_points):
                    offset = -window + 2.0 * window * k / (grid_points - 1)
                    candidate = list(angles)
                    candidate[i] = centre + offset
                    if angles is gammas:
                        value = evaluate(candidate, betas)
                    else:
                        value = evaluate(gammas, candidate)
                    if value < best - 1e-12:
                        best = value
                        angles[i] = candidate[i]
                history.append(best)
        gamma_window /= 2.0
        beta_window /= 2.0

    state = _state(problem, energies, tuple(gammas), tuple(betas))
    probabilities = tuple(state.probabilities())
    most_likely = max(range(len(probabilities)), key=lambda i: probabilities[i])
    return QaoaResult(
        gammas=tuple(gammas),
        betas=tuple(betas),
        expected_energy=best,
        most_likely_assignment=_assignment(most_likely, problem.n),
        most_likely_probability=probabilities[most_likely],
        probabilities=probabilities,
        evaluations=evaluations,
        history=tuple(history),
    )
