import itertools
import json
import math

import pytest

from quantumlab import (
    MaxCutProblem,
    QuboProblem,
    brute_force,
    energy,
    optimize_qaoa,
    qaoa_expected_energy,
    qaoa_state,
    to_qubo,
)
from quantumlab.cli import main


def test_zero_layers_is_uniform_with_mean_energy():
    problem = QuboProblem.from_matrix([[-1, 2], [2, -1]])
    state = qaoa_state(problem, [], [])
    assert state.probabilities() == pytest.approx([0.25] * 4)
    energies = [energy(problem, x) for x in itertools.product((0, 1), repeat=2)]
    assert qaoa_expected_energy(problem, [], []) == pytest.approx(
        sum(energies) / len(energies)
    )


def test_single_qubit_analytic_angles_concentrate_on_one_state():
    # Energies are E(0)=0, E(1)=-1. gamma=pi/2 gives (|0>+i|1>)/sqrt(2);
    # the beta=pi/4 mixer exp(-i beta X) maps that exactly to |0>.
    problem = QuboProblem.from_matrix([[-1]])
    state = qaoa_state(problem, [math.pi / 2], [math.pi / 4])
    assert state.probabilities() == pytest.approx([1.0, 0.0], abs=1e-12)
    assert state.norm() == pytest.approx(1.0)


def test_expected_energy_stays_between_exact_min_and_max():
    problem = QuboProblem.from_matrix(
        [[-1.0, 0.5, 2.0], [0.5, 1.0, -1.5], [2.0, -1.5, -0.5]]
    )
    energies = [energy(problem, x) for x in itertools.product((0, 1), repeat=3)]
    value = qaoa_expected_energy(problem, [0.7, -0.3], [0.4, 1.1])
    assert min(energies) - 1e-12 <= value <= max(energies) + 1e-12


def test_optimizer_concentrates_on_optimal_maxcut_assignments():
    graph = MaxCutProblem.from_edges(3, [(0, 1, 1), (1, 2, 1), (0, 2, 1)])
    problem = to_qubo(graph)
    result = optimize_qaoa(problem, layers=1)
    exact = brute_force(problem)
    assert result.expected_energy == pytest.approx(exact.energy, abs=1e-3)
    optimal_probability = sum(
        p
        for p, x in zip(
            result.probabilities, itertools.product((0, 1), repeat=3)
        )
        if energy(problem, x) == exact.energy
    )
    assert optimal_probability > 0.99
    assert sum(result.probabilities) == pytest.approx(1.0)
    assert result.history == tuple(sorted(result.history, reverse=True))


def test_optimizer_is_deterministic_and_reports_evaluations():
    problem = QuboProblem.from_matrix([[-1, 2], [2, -1]])
    first = optimize_qaoa(problem, layers=2, rounds=3, grid_points=9)
    second = optimize_qaoa(problem, layers=2, rounds=3, grid_points=9)
    assert first == second
    # 1 initial + rounds * (gammas + betas) * grid_points
    assert first.evaluations == 1 + 3 * 4 * 9


def test_mismatched_and_nonfinite_angles_rejected():
    problem = QuboProblem.from_matrix([[-1]])
    with pytest.raises(ValueError):
        qaoa_state(problem, [0.5], [])
    with pytest.raises(ValueError):
        qaoa_expected_energy(problem, [float("nan")], [0.5])
    with pytest.raises(ValueError):
        qaoa_expected_energy(problem, [0.5], [float("inf")])


def test_optimizer_parameter_validation():
    problem = QuboProblem.from_matrix([[-1]])
    with pytest.raises(ValueError):
        optimize_qaoa(problem, layers=0)
    with pytest.raises(ValueError):
        optimize_qaoa(problem, rounds=0)
    with pytest.raises(ValueError):
        optimize_qaoa(problem, grid_points=2)


def test_oversized_instance_refused_before_simulation():
    n = 17
    problem = QuboProblem.from_matrix(
        [[-1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    )
    with pytest.raises(ValueError, match="refused"):
        optimize_qaoa(problem)


def test_cli_qaoa_reports_expected_gap(tmp_path, capsys):
    path = tmp_path / "qubo.json"
    path.write_text(json.dumps({"matrix": [[-1, 2], [2, -1]]}))
    code = main(["qaoa", str(path), "--layers", "1"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["exact_energy"] == -1
    assert out["expected_gap"] == pytest.approx(0.0, abs=1e-3)
    assert out["most_likely_energy"] == -1
    assert 0.0 < out["most_likely_probability"] <= 1.0
