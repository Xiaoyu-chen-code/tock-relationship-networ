# Mutation experiment

Run: 2026-12-14T01:38:43.376315+00:00

Baseline: 72 passed out of 72 cases.

Each mutant is applied to a temporary copy of the source and tests. The normal project files are never changed. A syntax, import, collection, or timeout failure is an invalid experiment, not a caught semantic mistake.

| Mutant | Status | Failing cases | Cases run |
| --- | --- | ---: | ---: |
| inclusive_threshold | caught | 2 | 72 |
| absolute_correlation | caught | 4 | 72 |
| lifo_shortest_path | caught | 1 | 72 |
| fill_missing_prices | caught | 1 | 72 |
| population_volatility | caught | 1 | 72 |
| omit_initial_wealth | caught | 1 | 72 |
| filter_before_returns | caught | 1 | 72 |

These seven hand-selected mutations demonstrate that the tests detect specific plausible errors. They do not establish exhaustive coverage or prove that the software has no other defects.

## inclusive_threshold

Use >= instead of the specified strict > threshold

Tests that rejected this version:

- `tests.test_graph::test_edges_use_strict_positive_threshold_and_keep_isolates`
- `tests.test_graph::test_graph_and_matrix_components_match_independent_oracle[83-0.6]`

## absolute_correlation

Create edges for large negative correlations as well as positive ones

Tests that rejected this version:

- `tests.test_cli::test_summary_counts_both_ends_of_an_edge`
- `tests.test_cli::test_unreachable_path_is_json_null`
- `tests.test_graph::test_edges_use_strict_positive_threshold_and_keep_isolates`
- `tests.test_graph::test_graph_and_matrix_components_match_independent_oracle[83-0.6]`

## lifo_shortest_path

Replace the shortest-path BFS queue with a LIFO stack

Tests that rejected this version:

- `tests.test_graph::test_shortest_path_does_not_take_a_lifo_detour`

## fill_missing_prices

Forward-fill missing prices before calculating returns

Tests that rejected this version:

- `tests.test_data::test_missing_prices_are_not_filled_or_bridged_even_after_ticker_selection`

## population_volatility

Use population standard deviation instead of sample standard deviation

Tests that rejected this version:

- `tests.test_portfolio::test_daily_rebalanced_equal_weights_and_sample_volatility`

## omit_initial_wealth

Exclude initial wealth from the running peak used for drawdown

Tests that rejected this version:

- `tests.test_portfolio::test_drawdown_includes_initial_wealth_and_later_peaks[series0--0.1]`

## filter_before_returns

Slice prices first, losing the prior price for the first selected return

Tests that rejected this version:

- `tests.test_data::test_returns_use_chronological_prices_and_are_calculated_before_date_filter`
