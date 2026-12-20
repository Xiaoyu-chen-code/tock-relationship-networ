"""Stock relationship exploration with explicit data and graph contracts."""

from .data import DataValidationError, PriceDataset, correlation_matrix
from .graph import MatrixNetwork, StockNetwork, matrix_connected_components
from .portfolio import PortfolioMetrics, compare_portfolios

__all__ = [
    "DataValidationError",
    "PriceDataset",
    "correlation_matrix",
    "StockNetwork",
    "MatrixNetwork",
    "matrix_connected_components",
    "PortfolioMetrics",
    "compare_portfolios",
]
