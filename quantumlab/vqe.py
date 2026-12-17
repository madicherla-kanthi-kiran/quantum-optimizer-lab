"""A toy variational quantum eigensolver (VQE) parameter sweep.

Ansatz: one ``Ry(theta_i)`` per qubit, then a CNOT chain
``0->1->2...`` when there is more than one qubit. The Hamiltonian is a
sum of Pauli terms. Optimisation is a deterministic coordinate sweep:
each parameter is scanned on a grid, the best value kept, and the grid
is refined around it. That is slow and can stall in local minima, which
is exactly why it is labelled a toy — but it is reproducible, needs no
gradient machinery, and is easy to inspect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .statevector import Statevector, ry


@dataclass(frozen=True)
class PauliTerm:
    coefficient: float
    pauli: str


@dataclass(frozen=True)
class VqeResult:
    parameters: tuple[float, ...]
    energy: float
    evaluations: int
    history: tuple[float, ...]


def ansatz_state(parameters) -> Statevector:
    params = tuple(float(p) for p in parameters)
    if not params:
        raise ValueError("need at least one parameter")
    state = Statevector(len(params))
    for qubit, theta in enumerate(params):
        state.apply_single(ry(theta), qubit)
    for qubit in range(len(params) - 1):
        state.apply_cnot(qubit, qubit + 1)
    return state


def _normalise_terms(terms) -> tuple[PauliTerm, ...]:
    return tuple(
        t if isinstance(t, PauliTerm) else PauliTerm(float(t[0]), str(t[1]))
        for t in terms
    )


def expectation(parameters, terms) -> float:
    terms = _normalise_terms(terms)
    if not terms:
        raise ValueError("Hamiltonian needs at least one term")
    state = ansatz_state(parameters)
    return sum(t.coefficient * state.expectation_pauli(t.pauli) for t in terms)


def sweep(
    terms,
    n_qubits: int,
    *,
    rounds: int = 6,
    grid_points: int = 25,
) -> VqeResult:
    """Coordinate-descent grid sweep over the ansatz parameters.

    Round 0 scans each parameter over ``[-pi, pi]``; later rounds scan a
    window that halves each time around the current best value.
    """
    terms = _normalise_terms(terms)
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    for term in terms:
        if len(term.pauli) != n_qubits:
            raise ValueError("each Pauli string must match n_qubits")
    if rounds < 1 or grid_points < 3:
        raise ValueError("rounds >= 1 and grid_points >= 3 required")

    params = [0.0] * n_qubits
    evaluations = 0

    def evaluate(candidate) -> float:
        nonlocal evaluations
        evaluations += 1
        return expectation(candidate, terms)

    best = evaluate(params)
    history = [best]
    window = math.pi
    for _round in range(rounds):
        for i in range(n_qubits):
            centre = params[i]
            for k in range(grid_points):
                offset = -window + 2.0 * window * k / (grid_points - 1)
                candidate = list(params)
                candidate[i] = centre + offset
                value = evaluate(candidate)
                if value < best - 1e-12:
                    best = value
                    params = candidate
            history.append(best)
        window /= 2.0
    return VqeResult(
        parameters=tuple(params),
        energy=best,
        evaluations=evaluations,
        history=tuple(history),
    )
