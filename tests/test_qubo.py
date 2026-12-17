import itertools
import random

import pytest

from quantumlab import (
    QuboProblem,
    brute_force,
    energy,
    flip_delta,
    from_quadratic_form,
    simulated_annealing,
)


def random_problem(n, seed):
    rng = random.Random(seed)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        matrix[i][i] = rng.uniform(-2, 2)
        for j in range(i + 1, n):
            matrix[i][j] = matrix[j][i] = rng.uniform(-2, 2)
    return QuboProblem.from_matrix(matrix)


def test_energy_known_values():
    problem = QuboProblem.from_matrix([[-1, 2], [2, -1]])
    assert energy(problem, (0, 0)) == 0
    assert energy(problem, (1, 0)) == -1
    assert energy(problem, (0, 1)) == -1
    assert energy(problem, (1, 1)) == 0  # -1 -1 + 2, counted once


def test_from_quadratic_form_preserves_energy():
    matrix = [[-1.0, 0.5], [0.5, 2.0]]
    problem = from_quadratic_form(matrix)
    for bits in itertools.product((0, 1), repeat=2):
        quadratic = sum(
            matrix[i][j] * bits[i] * bits[j] for i in range(2) for j in range(2)
        )
        assert energy(problem, bits) == pytest.approx(quadratic)


def test_flip_delta_matches_energy_difference():
    problem = random_problem(8, seed=3)
    rng = random.Random(4)
    for _ in range(50):
        x = [rng.randint(0, 1) for _ in range(8)]
        i = rng.randrange(8)
        flipped = list(x)
        flipped[i] = 1 - flipped[i]
        assert flip_delta(problem, x, i) == pytest.approx(
            energy(problem, flipped) - energy(problem, x)
        )


def test_brute_force_finds_optimum():
    problem = QuboProblem.from_matrix([[-1, 2], [2, -1]])
    solution = brute_force(problem)
    assert solution.energy == -1
    assert solution.assignment in {(1, 0), (0, 1)}


def test_brute_force_refuses_large_n():
    problem = random_problem(25, seed=1)
    with pytest.raises(ValueError):
        brute_force(problem)


def test_validation():
    with pytest.raises(ValueError):
        QuboProblem.from_matrix([[1, 2], [3, 4]])  # not symmetric
    with pytest.raises(ValueError):
        QuboProblem.from_matrix([[1, 2, 3], [2, 1, 0]])  # not square
    problem = QuboProblem.from_matrix([[-1, 0], [0, -1]])
    with pytest.raises(ValueError):
        energy(problem, (1, 2))
    with pytest.raises(ValueError):
        energy(problem, (1,))


def test_annealing_reaches_exact_optimum_on_small_instances():
    for seed in range(5):
        problem = random_problem(12, seed=seed)
        exact = brute_force(problem)
        result = simulated_annealing(
            problem, sweeps=150, restarts=6, seed=seed
        )
        assert result.solution.energy == pytest.approx(exact.energy)
        assert energy(problem, result.solution.assignment) == pytest.approx(
            result.solution.energy
        )


def test_annealing_is_reproducible_with_seed():
    problem = random_problem(20, seed=9)
    first = simulated_annealing(problem, sweeps=50, restarts=3, seed=42)
    second = simulated_annealing(problem, sweeps=50, restarts=3, seed=42)
    assert first.solution == second.solution
    assert first.proposals == 3 * 50 * 20


def test_annealing_rejects_bad_parameters():
    problem = random_problem(4, seed=0)
    with pytest.raises(ValueError):
        simulated_annealing(problem, sweeps=0)
    with pytest.raises(ValueError):
        simulated_annealing(problem, t_start=0.1, t_end=1.0)
