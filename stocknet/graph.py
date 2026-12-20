"""Correlation networks and two implementations of connected components."""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from .data import DataValidationError


def _validate_matrix(correlations: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, float]:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number)):
        raise DataValidationError("The correlation threshold must be a number in [0, 1].")
    cutoff = float(threshold)
    if not np.isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise DataValidationError("The correlation threshold must be in [0, 1].")
    if not isinstance(correlations, pd.DataFrame):
        raise DataValidationError("Correlations must be a pandas DataFrame.")
    if correlations.shape[0] != correlations.shape[1]:
        raise DataValidationError("The correlation matrix must be square.")
    if not correlations.index.is_unique or not correlations.columns.is_unique:
        raise DataValidationError("Correlation labels must be unique.")
    labels = list(correlations.columns)
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise DataValidationError("Correlation labels must be nonempty ticker strings.")
    if set(correlations.index) != set(labels):
        raise DataValidationError("Correlation rows and columns must contain the same ticker labels.")
    nodes = sorted(labels)
    try:
        values = correlations.loc[nodes, nodes].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("Correlation values must be numeric or NaN.") from exc
    if np.isinf(values).any():
        raise DataValidationError("Correlations cannot contain infinity.")
    finite = values[np.isfinite(values)]
    if ((finite < -1) | (finite > 1)).any():
        raise DataValidationError("Finite correlations must lie in [-1, 1].")
    if not np.allclose(values, values.T, rtol=0, atol=1e-12, equal_nan=True):
        raise DataValidationError("The correlation matrix must be symmetric, including its missing values.")
    # Remove harmless roundoff asymmetry before the strict threshold test.
    values = (values + values.T) / 2
    return pd.DataFrame(values, index=nodes, columns=nodes), cutoff


def _ordered_components(groups: list[list[str]]) -> list[list[str]]:
    return sorted((sorted(group) for group in groups), key=lambda group: (-len(group), tuple(group)))


class StockNetwork:
    """An undirected graph of strictly positive above-threshold correlations.

    Every edge occurs in both adjacency dictionaries with the same weight.
    There are no self-edges. NaN correlations and negative correlations do not
    create edges. An isolated stock is retained as a one-node component.
    """

    def __init__(self, correlations: pd.DataFrame, threshold: float = 0.6):
        self.correlations, self.threshold = _validate_matrix(correlations, threshold)
        self.nodes = tuple(self.correlations.columns)
        self.adjacency: dict[str, dict[str, float]] = {node: {} for node in self.nodes}
        values = self.correlations.to_numpy()
        for i, source in enumerate(self.nodes):
            for j in range(i + 1, len(self.nodes)):
                weight = values[i, j]
                if np.isfinite(weight) and weight > self.threshold:
                    target = self.nodes[j]
                    self.adjacency[source][target] = float(weight)
                    self.adjacency[target][source] = float(weight)
        self.edge_count = sum(len(neighbors) for neighbors in self.adjacency.values()) // 2

    def _require_node(self, ticker: str) -> None:
        if ticker not in self.adjacency:
            raise KeyError(f"Unknown ticker: {ticker}")

    def neighbors(self, ticker: str, limit: int | None = None) -> list[tuple[str, float]]:
        """Return direct neighbors, descending by correlation and then ticker."""
        self._require_node(ticker)
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit <= 0:
                raise DataValidationError("The neighbor limit must be a positive integer.")
        result = sorted(self.adjacency[ticker].items(), key=lambda pair: (-pair[1], pair[0]))
        return result if limit is None else result[:int(limit)]

    def components(self) -> list[list[str]]:
        """BFS takes O(V + E); canonical output sorting adds O(V log V)."""
        visited: set[str] = set()
        groups: list[list[str]] = []
        for start in self.nodes:
            if start in visited:
                continue
            visited.add(start)
            queue = deque([start])
            group = []
            while queue:
                node = queue.popleft()
                group.append(node)
                for neighbor in self.adjacency[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            groups.append(group)
        return _ordered_components(groups)

    def shortest_path(self, source: str, target: str) -> list[str] | None:
        """Find a path with the fewest edges, not the largest correlation sum.

        Correlations are association strengths, not edge lengths. Neighbors
        are visited in ticker order so equal-hop paths are reproducible.
        """
        self._require_node(source)
        self._require_node(target)
        predecessors: dict[str, str | None] = {source: None}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            if node == target:
                path = []
                while node is not None:
                    path.append(node)
                    node = predecessors[node]
                return list(reversed(path))
            # Construction inserts each node's neighbors in ticker order.
            for neighbor in self.adjacency[node]:
                if neighbor not in predecessors:
                    predecessors[neighbor] = node
                    queue.append(neighbor)
        return None


class MatrixNetwork:
    """The same graph relation stored as a matrix, for a fair traversal baseline.

    Validation and canonicalization happen once at construction, just as they
    do for ``StockNetwork``. Components are found by scanning matrix rows;
    this class never builds an adjacency list or calls its traversal method.
    """

    def __init__(self, correlations: pd.DataFrame, threshold: float = 0.6):
        self.correlations, self.threshold = _validate_matrix(correlations, threshold)
        self.nodes = tuple(self.correlations.columns)
        self._values = self.correlations.to_numpy()

    def components(self) -> list[list[str]]:
        """Row scanning takes O(V^2); canonical sorting adds O(V log V)."""
        visited: set[int] = set()
        groups: list[list[str]] = []
        for start in range(len(self.nodes)):
            if start in visited:
                continue
            visited.add(start)
            queue = deque([start])
            group = []
            while queue:
                i = queue.popleft()
                group.append(self.nodes[i])
                for j in range(len(self.nodes)):
                    if j == i or j in visited:
                        continue
                    weight = self._values[i, j]
                    if np.isfinite(weight) and weight > self.threshold:
                        visited.add(j)
                        queue.append(j)
            groups.append(group)
        return _ordered_components(groups)


def matrix_connected_components(correlations: pd.DataFrame, threshold: float = 0.6) -> list[list[str]]:
    """Convenience wrapper including construction; use MatrixNetwork for timing."""
    return MatrixNetwork(correlations, threshold).components()
