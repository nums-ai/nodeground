# Figures and presentation

[Source guide](../README.md) · [Read a report](../../../docs/read-reports.md)

This directory renders prepared observations and statistics.
[report.py](../report.py) selects figures and writes their output inventory.

## Adding a figure

Start with `report.py` to see which inputs each selected figure receives, then read its renderer.
[analysis.py](../analysis.py) and [statistics.py](../statistics.py) calculate leaderboard statistics.
[resources.py](../resources.py) calculates resource summaries.
The metric, subgroup and pairwise renderers also calculate their figure-specific comparisons from prepared rows.

To add a figure, implement its renderer here and register the selection in `__init__.py` and `report.py`.
Keep shared visual styles in `style.py` and `palette.py`.
Put dataset-group rules in [data/groups.py](../data/groups.py).
[dataset_metadata.py](../dataset_metadata.py) loads their descriptors.

## Files

| File or directory | Responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Define available figures and the default selection. |
| [catalog.py](catalog.py) | Resolve model labels and keep local experiment names within each report. |
| [elo.py](elo.py) | Render leaderboard bars and confidence intervals. |
| [pareto_data.py](pareto_data.py) | Construct Pareto points from performance and resource summaries. |
| [pareto.py](pareto.py) | Render Pareto plots and label the frontier. |
| [label_layout.py](label_layout.py) | Place Pareto labels around points and other figure elements. |
| [metric_ranks.py](metric_ranks.py) | Calculate and render ranks for each test metric. |
| [winrate_matrix.py](winrate_matrix.py) | Render pairwise model win rates. |
| [subgroup_rank_matrix.py](subgroup_rank_matrix.py) | Calculate ranks within dataset groups and render their matrix. |
| [subgroup_rank_radar.py](subgroup_rank_radar.py) | Render ranks within dataset groups as a radar figure. |
| [dataset_groups.py](dataset_groups.py) | Assign group colors and markers, and define subgroup figure sections. |
| [style.py](style.py), [palette.py](palette.py) | Share typography, colors, axis and legend styles, and figure dimensions. |
| [assets/fonts/](assets/fonts/) | Provide bundled fonts, their license and source notice. |
