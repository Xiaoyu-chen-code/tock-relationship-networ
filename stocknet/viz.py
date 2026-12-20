"""Small, deterministic Plotly figures used by the Streamlit interface."""

from __future__ import annotations

from html import escape
from math import cos, pi, sin, sqrt
from typing import TYPE_CHECKING

import pandas as pd
import plotly.graph_objects as go

if TYPE_CHECKING:
    from stocknet.graph import StockNetwork


LINE_COLORS = ["#255C99", "#D47D28", "#25857A", "#8C5BA8", "#B64F66", "#657487"]


def _finish(figure: go.Figure, *, height: int = 360) -> go.Figure:
    """Apply shared styling without changing the data in a figure."""
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=12, r=14, t=24, b=12),
        font=dict(family="Arial, sans-serif", size=12, color="#263445"),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        hovermode="x unified",
    )
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(gridcolor="#E9EEF2", zerolinecolor="#CBD5DF")
    return figure


def line_figure(frame: pd.DataFrame, *, y_title: str, height: int = 360) -> go.Figure:
    """Plot dated series, preserving missing observations as gaps."""
    figure = go.Figure()
    for position, column in enumerate(frame.columns):
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[column],
                name=str(column),
                mode="lines",
                connectgaps=False,
                line=dict(color=LINE_COLORS[position % len(LINE_COLORS)], width=2),
                hovertemplate="%{y:.3f}<extra>%{fullData.name}</extra>",
            )
        )
    _finish(figure, height=height)
    figure.update_yaxes(title_text=y_title)
    return figure


def correlation_figure(correlations: pd.DataFrame) -> go.Figure:
    """Show the full signed correlation matrix, not a thresholded adjacency matrix."""
    labels = correlations.columns.tolist()
    figure = go.Figure(
        go.Heatmap(
            z=correlations.to_numpy(),
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale="RdBu",
            colorbar=dict(title="Pearson ρ", thickness=12),
            hoverongaps=False,
            hovertemplate="%{y} / %{x}<br>Correlation: %{z:.3f}<extra></extra>",
        )
    )
    _finish(figure, height=max(340, min(620, 28 * len(labels) + 100)))
    figure.update_layout(hovermode="closest", margin=dict(l=10, r=18, t=14, b=12))
    figure.update_yaxes(autorange="reversed", showgrid=False, scaleanchor="x")
    figure.update_xaxes(side="bottom", showgrid=False)
    return figure


def network_figure(
    network: StockNetwork,
    nodes: list[str],
    metadata: pd.DataFrame,
    *,
    max_edges: int = 400,
) -> tuple[go.Figure, int, int]:
    """Draw an induced graph view with a deterministic circular layout.

    Every displayed edge exists in the analytical graph. If the view is dense,
    only its strongest ``max_edges`` edges are drawn; the caller must disclose
    the displayed and total counts. Node size and color use the full graph's
    degree. This is a presentation limit, not a change to graph analysis.
    """
    shown = sorted(set(nodes))
    count = len(shown)
    positions = {
        node: (cos(2 * pi * i / max(count, 1)), sin(2 * pi * i / max(count, 1)))
        for i, node in enumerate(shown)
    }
    if count == 1:
        positions[shown[0]] = (0.0, 0.0)
    selected = set(shown)
    edges = sorted(
        (
            (left, right, weight)
            for left in shown
            for right, weight in network.adjacency[left].items()
            if right in selected and left < right
        ),
        key=lambda item: (-item[2], item[0], item[1]),
    )
    display_edges = edges[:max_edges]
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for left, right, _ in display_edges:
        edge_x.extend([positions[left][0], positions[right][0], None])
        edge_y.extend([positions[left][1], positions[right][1], None])

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(color="rgba(102,127,151,0.28)", width=1),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    hover_text = []
    for ticker in shown:
        name, sector = ticker, "Not provided"
        if ticker in metadata.index:
            if "name" in metadata.columns and pd.notna(metadata.loc[ticker, "name"]):
                name = str(metadata.loc[ticker, "name"])
            if "sector" in metadata.columns and pd.notna(metadata.loc[ticker, "sector"]):
                sector = str(metadata.loc[ticker, "sector"])
        hover_text.append(
            f"<b>{escape(ticker)}</b><br>{escape(name)}<br>{escape(sector)}"
            f"<br>Links in full graph: {len(network.adjacency[ticker])}"
        )
    degrees = [len(network.adjacency[node]) for node in shown]
    figure.add_trace(
        go.Scatter(
            x=[positions[node][0] for node in shown],
            y=[positions[node][1] for node in shown],
            mode="markers+text" if count <= 35 else "markers",
            text=shown,
            textposition="top center",
            textfont=dict(size=10, color="#25384A"),
            hovertext=hover_text,
            hovertemplate="%{hovertext}<extra></extra>",
            marker=dict(
                size=[12 + min(15, 2 * sqrt(degree)) for degree in degrees],
                color=degrees,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Full-graph<br>degree", thickness=12),
                line=dict(color="white", width=1.3),
            ),
            showlegend=False,
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=460,
        margin=dict(l=36, r=18, t=36, b=30),
        hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, range=[-1.18, 1.18]),
        yaxis=dict(visible=False, range=[-1.18, 1.18], scaleanchor="x", scaleratio=1),
    )
    return figure, len(display_edges), len(edges)
