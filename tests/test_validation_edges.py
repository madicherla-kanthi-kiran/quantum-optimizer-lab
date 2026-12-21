"""Edge cases: non-finite inputs and exact small-instance behaviour."""

import itertools
import math

import pytest

from quantumlab.grover import grover, optimal_iterations
from quantumlab.maxcut import MaxCutProblem
from quantumlab.qubo import QuboProblem, brute_force, energy, from_quadratic_form
from quantumlab.statevector import HADAMARD, Statevector


def test_qubo_rejects_non_finite_entries():
    with pytest.raises(ValueError):
        QuboProblem.from_matrix([[math.nan]])
    with pytest.raises(ValueError):
        QuboProblem.from_matrix([[0.0, math.inf], [math.inf, 0.0]])


def test_maxcut_rejects_non_finite_weights():
    with pytest.raises(ValueError):
        MaxCutProblem.from_edges(2, [(0, 1, math.nan)])


def test_from_quadratic_form_handles_asymmetric_input():
    # x^T Q x only sees Q[i][j] + Q[j][i]; conversion must preserve
    # the energy of every assignment even when Q is not symmetric.
    raw = [[-1.0, 2.0, 0.5], [0.0, -2.0, 1.0], [1.5, -1.0, 0.0]]
    problem = from_quadratic_form(raw)
    for bits in itertools.product((0, 1), repeat=3):
        quadratic = sum(raw[i][j] * bits[i] * bits[j]
                        for i in range(3) for j in range(3))
        assert energy(problem, bits) == pytest.approx(quadratic)


def test_brute_force_single_variable():
    solution = brute_force(QuboProblem.from_matrix([[-3.0]]))
    assert solution.assignment == (1,)
    assert solution.energy == -3.0
    solution = brute_force(QuboProblem.from_matrix([[2.0]]))
    assert solution.assignment == (0,)
    assert solution.energy == 0.0


def test_grover_all_states_marked():
    assert optimal_iterations(2, 4) == 0
    result = grover(2, [0, 1, 2, 3])
    assert result.success_probability == pytest.approx(1.0)


def test_statevector_norm_survives_gates():
    state = Statevector(3)
    for qubit in range(3):
        state.apply_single(HADAMARD, qubit)
    state.apply_cnot(0, 1)
    state.apply_cnot(1, 2)
    assert state.norm() == pytest.approx(1.0)
    assert sum(state.probabilities()) == pytest.approx(1.0)
