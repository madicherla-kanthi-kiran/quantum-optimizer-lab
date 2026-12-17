import math

import pytest

from quantumlab import Statevector, expectation, grover, optimal_iterations, sweep
from quantumlab.statevector import HADAMARD, PAULI_X, ry


def test_hadamard_superposition():
    state = Statevector(1)
    state.apply_single(HADAMARD, 0)
    assert state.probabilities() == pytest.approx([0.5, 0.5])
    assert state.norm() == pytest.approx(1.0)


def test_bell_state_via_cnot():
    state = Statevector(2)
    state.apply_single(HADAMARD, 0)
    state.apply_cnot(0, 1)
    assert state.probabilities() == pytest.approx([0.5, 0.0, 0.0, 0.5])
    assert state.expectation_pauli("ZZ") == pytest.approx(1.0)
    assert state.expectation_pauli("ZI") == pytest.approx(0.0)


def test_ry_pi_flips_qubit():
    state = Statevector(1)
    state.apply_single(ry(math.pi), 0)
    assert state.probabilities() == pytest.approx([0.0, 1.0], abs=1e-12)


def test_pauli_x_and_validation():
    state = Statevector(1)
    state.apply_single(PAULI_X, 0)
    assert state.expectation_pauli("Z") == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        state.expectation_pauli("Q")
    with pytest.raises(ValueError):
        Statevector(21)
    with pytest.raises(ValueError):
        state.apply_cnot(0, 0)


def test_grover_amplifies_marked_state():
    result = grover(4, marked=[5])
    assert result.most_likely == 5
    # 16 states, 1 marked: optimal run succeeds with probability > 0.9.
    assert result.success_probability > 0.9
    assert sum(result.probabilities) == pytest.approx(1.0)


def test_grover_zero_iterations_is_uniform():
    result = grover(3, marked=[2], iterations=0)
    assert result.success_probability == pytest.approx(1 / 8)


def test_grover_multiple_marked_and_validation():
    result = grover(5, marked=[1, 2, 3])
    assert result.success_probability > 0.8
    assert optimal_iterations(4, 16) == 0
    with pytest.raises(ValueError):
        grover(2, marked=[9])
    with pytest.raises(ValueError):
        grover(2, marked=[])


def test_vqe_single_qubit_ground_energy():
    # H = Z has ground energy -1 at |1>; Ry(pi) reaches it.
    result = sweep([(-1.0, "Z")], 1)  # H = -Z, ground state |0>, E = -1
    assert result.energy == pytest.approx(-1.0, abs=1e-6)


def test_vqe_transverse_field():
    # H = Z + 0.5 X has eigenvalues +/- sqrt(1 + 0.25).
    result = sweep([(1.0, "Z"), (0.5, "X")], 1)
    assert result.energy == pytest.approx(-math.sqrt(1.25), abs=1e-3)
    assert expectation(result.parameters, [(1.0, "Z"), (0.5, "X")]) == (
        pytest.approx(result.energy)
    )


def test_vqe_two_qubit_ising():
    # H = -Z0 Z1 favours aligned qubits; |00> already gives E = -1.
    result = sweep([(-1.0, "ZZ")], 2)
    assert result.energy == pytest.approx(-1.0, abs=1e-6)
    assert result.evaluations > 0
    # History is non-increasing: the sweep never accepts a worse energy.
    assert all(
        b <= a + 1e-12 for a, b in zip(result.history, result.history[1:])
    )


def test_vqe_validation():
    with pytest.raises(ValueError):
        sweep([(1.0, "ZZ")], 1)
    with pytest.raises(ValueError):
        expectation([0.0], [])
