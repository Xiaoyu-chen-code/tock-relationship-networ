"""Graph behavior checked against small counterexamples and a union-find oracle."""

import numpy as np
import pandas as pd
import pytest

from stocknet.graph import StockNetwork, matrix_connected_components


def correlations(nodes, edges):
    """Synthetic symmetric inputs; unspecified pairs have zero correlation."""
    matrix = pd.DataFrame(np.eye(len(nodes)), index=nodes, columns=nodes)
    for left, right, value in edges:
        matrix.loc[left, right] = matrix.loc[right, left] = value
    return matrix


def component_oracle(matrix, threshold):
    """Independent disjoint-set reference, not BFS or a production helper."""
    nodes = sorted(matrix.index)
    parent = {node: node for node in nodes}

    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node

    for i, left in enumerate(nodes):
        for right in nodes[i + 1 :]:
            value = matrix.loc[left, right]
            if pd.notna(value) and value > threshold:
                parent[root(left)] = root(right)

    groups = {}
    for node in nodes:
        groups.setdefault(root(node), []).append(node)
    return sorted(groups.values(), key=lambda group: (-len(group), tuple(group)))


def test_edges_use_strict_positive_threshold_and_keep_isolates():
    just_above = np.nextafter(0.6, 1.0)
    matrix = correlations(
        ["D", "B", "E", "C", "A"],
        [("A", "B", 0.6), ("A", "C", just_above),
         ("A", "D", -0.95), ("A", "E", np.nan), ("B", "D", 0.9)],
    )
    graph = StockNetwork(matrix, threshold=0.6)
    assert graph.nodes == ("A", "B", "C", "D", "E")
    assert graph.adjacency == {
        "A": {"C": just_above}, "B": {"D": 0.9},
        "C": {"A": just_above}, "D": {"B": 0.9}, "E": {},
    }
    assert graph.edge_count == 2
    assert all(node not in graph.adjacency[node] for node in graph.nodes)


def test_neighbor_ranking_breaks_weight_ties_by_ticker_and_obeys_limit():
    graph = StockNetwork(
        correlations(["A", "D", "C", "B"],
                     [("A", "D", 0.8), ("A", "C", 0.9), ("A", "B", 0.9)])
    )
    assert graph.neighbors("A") == [("B", 0.9), ("C", 0.9), ("D", 0.8)]
    assert graph.neighbors("A", limit=2) == [("B", 0.9), ("C", 0.9)]
    with pytest.raises(KeyError):
        graph.neighbors("UNKNOWN")


@pytest.mark.parametrize("limit", [0, -1, 1.5])
def test_neighbor_limits_must_be_positive_integers(limit):
    graph = StockNetwork(correlations(["A"], []))
    with pytest.raises(ValueError):
        graph.neighbors("A", limit=limit)


def test_components_include_singletons_and_have_deterministic_order():
    graph = StockNetwork(
        correlations(["F", "D", "B", "E", "C", "A"],
                     [("A", "B", 0.8), ("C", "D", 0.9)])
    )
    assert graph.components() == [["A", "B"], ["C", "D"], ["E"], ["F"]]


def test_indirect_connection_does_not_require_every_pair_to_be_an_edge():
    graph = StockNetwork(
        correlations(["A", "B", "C"], [("A", "B", 0.8), ("B", "C", 0.8)])
    )
    assert graph.components() == [["A", "B", "C"]]
    assert "C" not in graph.adjacency["A"]
    assert graph.shortest_path("A", "C") == ["A", "B", "C"]


def test_shortest_path_minimizes_hops_not_dfs_order_or_correlation_cost():
    # A-B-C-D-T has stronger edges but more hops than A-Z-T.
    graph = StockNetwork(
        correlations(
            ["A", "B", "C", "D", "T", "Z", "I"],
            [("A", "B", 0.99), ("B", "C", 0.99), ("C", "D", 0.99),
             ("D", "T", 0.99), ("A", "Z", 0.65), ("Z", "T", 0.65)],
        )
    )
    assert graph.shortest_path("A", "T") == ["A", "Z", "T"]
    assert graph.shortest_path("A", "A") == ["A"]
    assert graph.shortest_path("A", "I") is None
    assert graph.shortest_path("I", "I") == ["I"]
    with pytest.raises(KeyError):
        graph.shortest_path("UNKNOWN", "A")
    with pytest.raises(KeyError):
        graph.shortest_path("A", "UNKNOWN")


def test_shortest_path_does_not_take_a_lifo_detour():
    # The two routes take two and four hops. A stack visits Z before B.
    nodes = list("ABTXYZ")
    matrix = pd.DataFrame(0.5, index=nodes, columns=nodes)
    for node in nodes:
        matrix.loc[node, node] = 1.0
    for route in ("ABT", "AZYXT"):
        for left, right in zip(route, route[1:]):
            matrix.loc[left, right] = matrix.loc[right, left] = 0.7
    graph = StockNetwork(matrix, threshold=0.6)
    assert graph.shortest_path("A", "T") == ["A", "B", "T"]


def test_row_and_column_permutations_are_aligned_by_ticker():
    matrix = correlations(["A", "B", "C"], [("A", "B", 0.8), ("B", "C", 0.4)])
    reordered = matrix.loc[["C", "A", "B"], ["B", "C", "A"]]
    graph = StockNetwork(reordered)
    assert graph.adjacency == {"A": {"B": 0.8}, "B": {"A": 0.8}, "C": {}}
    assert matrix_connected_components(reordered) == [["A", "B"], ["C"]]


@pytest.mark.parametrize("threshold", [-0.01, 1.01, np.inf, np.nan])
def test_invalid_thresholds_are_rejected(threshold):
    with pytest.raises(ValueError):
        StockNetwork(correlations(["A", "B"], []), threshold=threshold)


@pytest.mark.parametrize(
    "bad",
    [
        pd.DataFrame([[1, 0]], index=["A"], columns=["A", "B"]),
        pd.DataFrame(np.eye(2), index=["A", "B"], columns=["A", "C"]),
        pd.DataFrame(np.eye(2), index=["A", "A"], columns=["A", "A"]),
        pd.DataFrame([[1, 0.8], [0.7, 1]], index=["A", "B"], columns=["A", "B"]),
        pd.DataFrame([[1, np.nan], [0.8, 1]], index=["A", "B"], columns=["A", "B"]),
        correlations(["A", "B"], [("A", "B", np.inf)]),
        correlations(["A", "B"], [("A", "B", 1.01)]),
    ],
    ids=["nonsquare", "label_mismatch", "duplicate_labels", "asymmetric",
         "asymmetric_nan", "infinite", "outside_correlation_range"],
)
def test_invalid_correlation_matrices_are_rejected(bad):
    with pytest.raises(ValueError):
        StockNetwork(bad)
    with pytest.raises(ValueError):
        matrix_connected_components(bad)


@pytest.mark.parametrize("seed,threshold", [(12, 0), (83, 0.6), (109, 1)])
def test_graph_and_matrix_components_match_independent_oracle(seed, threshold):
    rng = np.random.default_rng(seed)
    values = rng.uniform(-1, 1, size=(12, 12))
    values = (values + values.T) / 2
    np.fill_diagonal(values, 1)
    values[0, 1] = values[1, 0] = 0.6
    values[2, 3] = values[3, 2] = np.nan
    nodes = [f"S{i:02d}" for i in range(12)]
    matrix = pd.DataFrame(values, index=nodes, columns=nodes)
    expected = component_oracle(matrix, threshold)
    assert StockNetwork(matrix, threshold).components() == expected
    assert matrix_connected_components(matrix, threshold) == expected


def test_matrix_baseline_does_not_delegate_to_adjacency_components(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("The matrix baseline delegated to the graph algorithm")

    monkeypatch.setattr(StockNetwork, "components", forbidden)
    matrix = correlations(["A", "B", "C"], [("A", "B", 0.8)])
    assert matrix_connected_components(matrix) == [["A", "B"], ["C"]]
