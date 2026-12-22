"""Quantum optimizer lab: QUBO, annealing, MaxCut, Grover, toy VQE."""

from .anneal import AnnealResult, simulated_annealing
from .grover import GroverResult, grover, optimal_iterations
from .maxcut import MaxCutProblem, cut_value, to_qubo
from .qaoa import QaoaResult, optimize_qaoa, qaoa_expected_energy, qaoa_state
from .qubo import (
    QuboProblem,
    Solution,
    brute_force,
    energy,
    flip_delta,
    from_quadratic_form,
)
from .statevector import Statevector
from .vqe import PauliTerm, VqeResult, expectation, sweep

__version__ = "0.1.0"

__all__ = [
    "AnnealResult",
    "GroverResult",
    "MaxCutProblem",
    "PauliTerm",
    "QaoaResult",
    "QuboProblem",
    "Solution",
    "Statevector",
    "VqeResult",
    "brute_force",
    "cut_value",
    "energy",
    "expectation",
    "flip_delta",
    "from_quadratic_form",
    "grover",
    "optimal_iterations",
    "optimize_qaoa",
    "qaoa_expected_energy",
    "qaoa_state",
    "simulated_annealing",
    "sweep",
    "to_qubo",
]
