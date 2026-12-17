import itertools

import pytest

from quantumlab import MaxCutProblem, brute_force, cut_value, energy, to_qubo


def triangle():
    return MaxCutProblem.from_edges(3, [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)])


def test_cut_value():
    graph = triangle()
    assert cut_value(graph, (0, 0, 0)) == 0
    assert cut_value(graph, (1, 0, 0)) == 2
    assert cut_value(graph, (1, 1, 0)) == 2


def test_qubo_energy_is_negative_cut_for_every_assignment():
    graph = MaxCutProblem.from_edges(
        4, [(0, 1, 2.0), (1, 2, -0.5), (2, 3, 1.5), (0, 3, 1.0), (0, 2, 0.25)]
    )
    qubo = to_qubo(graph)
    for bits in itertools.product((0, 1), repeat=4):
        assert energy(qubo, bits) == pytest.approx(-cut_value(graph, bits))


def test_brute_force_maxcut_triangle():
    graph = triangle()
    solution = brute_force(to_qubo(graph))
    assert cut_value(graph, solution.assignment) == 2


def test_edge_normalisation_and_validation():
    graph = MaxCutProblem.from_edges(2, [(1, 0, 3.0)])  # reversed endpoints
    assert graph.edges == ((0, 1, 3.0),)
    with pytest.raises(ValueError):
        MaxCutProblem.from_edges(2, [(0, 0, 1.0)])  # self-loop
    with pytest.raises(ValueError):
        MaxCutProblem.from_edges(2, [(0, 1, 1.0), (1, 0, 2.0)])  # duplicate
    with pytest.raises(ValueError):
        MaxCutProblem.from_edges(2, [(0, 5, 1.0)])  # out of range
