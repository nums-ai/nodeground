"""Calculate within-subgroup ranks and render a rank matrix."""
from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.transforms import Transform, blended_transform_factory

from nodeground.dataset_metadata import load_dataset_assignments

from .dataset_groups import figure_6_subgroup_dimensions
from .style import (
    AXES_FRAME_ALPHA,
    AXES_FRAME_COLOR,
    METHOD_LABEL_FONTWEIGHT,
    SUBGROUP_RANK_COLORS,
    TICK_COLOR,
    apply_paper_style,
    finish_paper_axes,
    figure_paths,
    method_label_color,
    save_paper_figure,
)

@dataclass(frozen=True)
class MatrixColumn:
    """One displayed subgroup or evaluation column."""

    section: str
    dimension_key: str
    dimension_label: str
    label: str
    datasets: tuple[str, ...]


@dataclass(frozen=True)
class SubgroupRankMatrix:
    """Computed Figure 6 values in display order."""

    columns: tuple[MatrixColumn, ...]
    method_order: tuple[str, ...]
    relative_ranks: np.ndarray
    mean_ranks: np.ndarray
    leaders: tuple[tuple[str, ...], ...]


def load_accuracy_runs(
    input_path: Path | None,
    split_name: str,
    datasets: tuple[str, ...],
    methods: tuple[tuple[str, str, str], ...],
    indices: tuple[int, ...] = tuple(range(5)),
    *,
    rows: Iterable[Mapping[str, object]] | None = None,
) -> dict[str, dict[tuple[str, int], float]]:
    dataset_set = set(datasets)
    method_names = {display for display, _family, _method in methods}
    values: dict[str, dict[tuple[str, int], float]] = {
        method: {} for method in method_names
    }
    if rows is None and input_path is None:
        raise ValueError("Predictive rows or an input path are required")
    source = nullcontext(None) if rows is not None else input_path.open(newline="", encoding="utf-8")
    with source as handle:
        for row in rows if rows is not None else csv.DictReader(handle):
            if (
                row["split"] != split_name
                or row["dataset"] not in dataset_set
                or row["method"] not in method_names
            ):
                continue
            method = row["method"]
            run_key = row["dataset"], int(row["index"])
            if run_key in values[method]:
                raise RuntimeError(
                    f"Duplicate predictive accuracy row: {method}/{run_key}"
                )
            values[method][run_key] = float(row["effective_accuracy_test"])

    expected = {(dataset, index) for dataset in datasets for index in indices}
    incomplete = {
        method: sorted(expected - set(method_values))
        for method, method_values in values.items()
        if set(method_values) != expected
    }
    if incomplete:
        raise RuntimeError(f"Predictive accuracy table is incomplete: {incomplete}")
    return values


def load_primary_runs(
    input_path: Path | None,
    split_name: str,
    datasets: tuple[str, ...],
    methods: tuple[tuple[str, str, str], ...],
    indices: tuple[int, ...] = tuple(range(5)),
    *,
    rows: Iterable[Mapping[str, object]] | None = None,
) -> dict[str, dict[tuple[str, int], float]]:
    """Load binary AUROC and multiclass Accuracy as one primary-score table."""
    dataset_set = set(datasets)
    method_names = {display for display, _family, _method in methods}
    values: dict[str, dict[tuple[str, int], float]] = {
        method: {} for method in method_names
    }
    if rows is None and input_path is None:
        raise ValueError("Predictive rows or an input path are required")
    source = nullcontext(None) if rows is not None else input_path.open(newline="", encoding="utf-8")
    with source as handle:
        for row in rows if rows is not None else csv.DictReader(handle):
            if (
                row["split"] != split_name
                or row["dataset"] not in dataset_set
                or row["method"] not in method_names
            ):
                continue
            method = row["method"]
            run_key = row["dataset"], int(row["index"])
            if run_key in values[method]:
                raise RuntimeError(
                    f"Duplicate predictive primary-metric row: {method}/{run_key}"
                )
            metric_column = (
                "effective_auroc_test" if row["task_type"] == "binary" else "effective_accuracy_test"
            )
            raw_value = row.get(metric_column, "")
            try:
                value = float(raw_value)
            except (TypeError, ValueError) as error:
                raise RuntimeError(
                    f"Missing finite {metric_column}: {method}/{run_key}"
                ) from error
            if not math.isfinite(value):
                raise RuntimeError(
                    f"Missing finite {metric_column}: {method}/{run_key}"
                )
            values[method][run_key] = value

    expected = {(dataset, index) for dataset in datasets for index in indices}
    incomplete = {
        method: sorted(expected - set(method_values))
        for method, method_values in values.items()
        if set(method_values) != expected
    }
    if incomplete:
        raise RuntimeError(
            f"Predictive primary-metric table is incomplete: {incomplete}"
        )
    return values


def _descending_average_ranks(values: dict[str, float]) -> dict[str, float]:
    """Rank larger values first, averaging ties within absolute tolerance 1e-12."""
    ordered = sorted(values.items(), key=lambda item: (-item[1], item[0]))
    ranks: dict[str, float] = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and math.isclose(
            ordered[end][1], ordered[start][1], rel_tol=0.0, abs_tol=1e-12
        ):
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for method, _value in ordered[start:end]:
            ranks[method] = average_rank
        start = end
    return ranks


def _dataset_ranks(
    datasets: tuple[str, ...],
    method_names: tuple[str, ...],
    score_runs: dict[str, dict[tuple[str, int], float]],
    indices: tuple[int, ...],
) -> dict[str, dict[str, float]]:
    return {
        dataset: _descending_average_ranks(
            {
                method: mean(score_runs[method][dataset, index] for index in indices)
                for method in method_names
            }
        )
        for dataset in datasets
    }


def _matrix_columns(
    datasets: tuple[str, ...],
    assignments: dict[str, dict[str, str]],
    *,
    minimum_group_size: int,
) -> tuple[MatrixColumn, ...]:
    columns = []
    for section, dimensions in figure_6_subgroup_dimensions():
        for dimension_key, dimension_label, group_labels in dimensions:
            for group_label in group_labels:
                members = tuple(
                    dataset
                    for dataset in datasets
                    if assignments[dataset][dimension_key] == group_label
                )
                if len(members) >= minimum_group_size:
                    columns.append(
                        MatrixColumn(
                            section,
                            dimension_key,
                            dimension_label,
                            group_label,
                            members,
                        )
                    )
    return tuple(columns)


def compute_subgroup_rank_matrix(
    datasets: tuple[str, ...],
    methods: tuple[tuple[str, str, str], ...],
    score_runs: dict[str, dict[tuple[str, int], float]],
    assignments: dict[str, dict[str, str]],
    *,
    minimum_group_size: int = 2,
    indices: tuple[int, ...] = tuple(range(5)),
) -> SubgroupRankMatrix:
    """Compute normalized within-subgroup score ranks and leaders."""
    method_names = tuple(display for display, _family, _method in methods)
    if len(method_names) < 2:
        raise RuntimeError("Figure 6 needs at least two methods")
    full_ranks = _dataset_ranks(datasets, method_names, score_runs, indices)
    columns = _matrix_columns(
        datasets, assignments, minimum_group_size=minimum_group_size
    )

    mean_ranks = np.empty((len(method_names), len(columns)), dtype=float)
    for method_index, method in enumerate(method_names):
        for column_index, column in enumerate(columns):
            mean_ranks[method_index, column_index] = mean(
                full_ranks[dataset][method] for dataset in column.datasets
            )

    midpoint = (len(method_names) + 1.0) / 2.0
    half_span = (len(method_names) - 1.0) / 2.0
    relative_ranks = (mean_ranks - midpoint) / half_span
    leaders = tuple(
        tuple(
            method_names[index]
            for index in np.flatnonzero(
                np.isclose(
                    mean_ranks[:, column_index],
                    mean_ranks[:, column_index].min(),
                    rtol=0.0,
                    atol=1e-12,
                )
            )
        )
        for column_index in range(len(columns))
    )
    overall_mean_ranks = {
        method: mean(full_ranks[dataset][method] for dataset in datasets)
        for method in method_names
    }
    order = tuple(
        sorted(
            range(len(method_names)),
            key=lambda index: (
                overall_mean_ranks[method_names[index]],
                method_names[index],
            ),
        )
    )
    return SubgroupRankMatrix(
        columns=columns,
        method_order=tuple(method_names[index] for index in order),
        relative_ranks=relative_ranks[np.asarray(order)],
        mean_ranks=mean_ranks[np.asarray(order)],
        leaders=leaders,
    )


def _contiguous_spans(
    columns: tuple[MatrixColumn, ...], attribute: str
) -> tuple[tuple[str, int, int], ...]:
    spans = []
    start = 0
    while start < len(columns):
        value = str(getattr(columns[start], attribute))
        end = start + 1
        while end < len(columns) and getattr(columns[end], attribute) == value:
            end += 1
        spans.append((value, start, end))
        start = end
    return tuple(spans)


def _draw_matrix(
    figure: plt.Figure,
    axis: plt.Axes,
    matrix: SubgroupRankMatrix,
    *,
    matrix_axes_bounds: tuple[float, float, float, float],
    method_label_fontsize: float,
    subgroup_label_fontsize: float,
    cell_grid_linewidth: float,
    cell_grid_alpha: float,
    colorbar_tick_fontsize: float,
) -> None:
    cmap = LinearSegmentedColormap.from_list(
        "subgroup-rank",
        (
            SUBGROUP_RANK_COLORS["better"],
            SUBGROUP_RANK_COLORS["average"],
            SUBGROUP_RANK_COLORS["worse"],
        ),
    )
    mesh = axis.pcolormesh(
        np.arange(matrix.relative_ranks.shape[1] + 1) - 0.5,
        np.arange(matrix.relative_ranks.shape[0] + 1) - 0.5,
        matrix.relative_ranks,
        cmap=cmap,
        norm=Normalize(vmin=-1.0, vmax=1.0),
        shading="flat",
        edgecolors=(1.0, 1.0, 1.0, cell_grid_alpha),
        linewidth=cell_grid_linewidth,
        antialiased=True,
        rasterized=False,
    )
    axis.set_ylim(matrix.relative_ranks.shape[0] - 0.5, -0.5)

    axis.set_yticks(range(len(matrix.method_order)))
    axis.set_yticklabels(
        matrix.method_order,
        fontsize=method_label_fontsize,
        fontweight=METHOD_LABEL_FONTWEIGHT,
    )
    for label in axis.get_yticklabels():
        label.set_color(method_label_color(label.get_text()))
    axis.tick_params(axis="y", length=0, pad=3)
    axis.set_xticks(range(len(matrix.columns)))
    axis.set_xticklabels(
        [column.label for column in matrix.columns],
        rotation=48,
        ha="right",
        rotation_mode="anchor",
        fontsize=subgroup_label_fontsize,
        fontweight="regular",
        color=TICK_COLOR,
    )
    axis.tick_params(
        axis="x",
        direction="out",
        length=3.0,
        width=0.8,
        color=TICK_COLOR,
        pad=2,
    )

    axis.set_xlim(-0.5, len(matrix.columns) - 0.5)
    axis.set_ylim(len(matrix.method_order) - 0.5, -0.5)
    finish_paper_axes(axis)
    colorbar_axis = figure.add_axes(
        (0.925, matrix_axes_bounds[1], 0.012, matrix_axes_bounds[3])
    )
    colorbar = figure.colorbar(mesh, cax=colorbar_axis, ticks=(-1, 0, 1))
    colorbar.set_ticklabels(("Better", "Average", "Worse"))
    colorbar.ax.invert_yaxis()
    colorbar.ax.tick_params(
        labelsize=colorbar_tick_fontsize, colors=TICK_COLOR, length=0
    )
    colorbar.outline.set_edgecolor(AXES_FRAME_COLOR)
    colorbar.outline.set_linewidth(0.8)


def _draw_leader_markers(
    axis: plt.Axes,
    matrix: SubgroupRankMatrix,
    *,
    figure_width: float,
    figure_height: float,
    matrix_axes_bounds: tuple[float, float, float, float],
    leader_marker_cell_fraction: float,
    leader_marker_linewidth: float,
) -> None:
    method_position = {
        method: index for index, method in enumerate(matrix.method_order)
    }
    leader_x = []
    leader_y = []
    for column_index, leaders in enumerate(matrix.leaders):
        for method in leaders:
            leader_x.append(column_index)
            leader_y.append(method_position[method])
    cell_width_points = 72 * figure_width * matrix_axes_bounds[2] / len(matrix.columns)
    cell_height_points = 72 * figure_height * matrix_axes_bounds[3] / len(matrix.method_order)
    leader_marker_size = (
        leader_marker_cell_fraction * min(cell_width_points, cell_height_points)
    ) ** 2
    axis.scatter(
        leader_x,
        leader_y,
        s=leader_marker_size,
        marker="o",
        facecolors=SUBGROUP_RANK_COLORS["leader"],
        edgecolors="white",
        linewidths=leader_marker_linewidth,
        zorder=5,
    )


def _draw_dimension_headers(
    axis: plt.Axes,
    matrix: SubgroupRankMatrix,
    dimension_spans: tuple[tuple[str, int, int], ...],
    transform: Transform,
    *,
    dimension_label_fontsize: float,
    dimension_label_y: float,
    dimension_range_gap: float,
    dimension_range_inset: float,
    dimension_range_linewidth: float,
    dimension_range_cap_height: float,
) -> None:
    for label, start, end in dimension_spans:
        center = (start + end - 1) / 2.0
        axis.text(
            center,
            dimension_label_y,
            label,
            transform=transform,
            ha="center",
            va="center",
            fontsize=dimension_label_fontsize,
            fontweight="medium",
            linespacing=1.0,
            color="#444444",
            clip_on=False,
        )
        left = start - 0.5 + dimension_range_inset
        right = end - 0.5 - dimension_range_inset
        half_gap = min(
            dimension_range_gap * (end - start),
            (right - left) * 0.40,
        )
        for x_values in ((left, center - half_gap), (center + half_gap, right)):
            axis.plot(
                x_values,
                (dimension_label_y, dimension_label_y),
                transform=transform,
                color=AXES_FRAME_COLOR,
                alpha=AXES_FRAME_ALPHA,
                linewidth=dimension_range_linewidth,
                solid_capstyle="round",
                clip_on=False,
            )
        for edge in (left, right):
            axis.plot(
                (edge, edge),
                (
                    dimension_label_y - dimension_range_cap_height,
                    dimension_label_y + dimension_range_cap_height,
                ),
                transform=transform,
                color=AXES_FRAME_COLOR,
                alpha=AXES_FRAME_ALPHA,
                linewidth=dimension_range_linewidth,
                solid_capstyle="round",
                clip_on=False,
            )
        if end < len(matrix.columns):
            axis.axvline(
                end - 0.5,
                color=AXES_FRAME_COLOR,
                alpha=AXES_FRAME_ALPHA,
                linewidth=0.75,
                zorder=4,
            )


def _draw_section_headers(
    axis: plt.Axes,
    matrix: SubgroupRankMatrix,
    section_spans: tuple[tuple[str, int, int], ...],
    transform: Transform,
    *,
    section_label_fontsize: float,
    section_label_y: float,
    section_range_gap: float,
    section_range_inset: float,
    section_range_linewidth: float,
    section_range_cap_height: float,
) -> None:
    for label, start, end in section_spans:
        center = (start + end - 1) / 2.0
        axis.text(
            center,
            section_label_y,
            label,
            transform=transform,
            ha="center",
            va="center",
            fontsize=section_label_fontsize,
            fontweight="medium",
            color="#222222",
            clip_on=False,
        )
        left = start - 0.5 + section_range_inset
        right = end - 0.5 - section_range_inset
        half_gap = min(section_range_gap * (end - start), (right - left) * 0.36)
        axis.plot(
            (left, center - half_gap),
            (section_label_y, section_label_y),
            transform=transform,
            color=AXES_FRAME_COLOR,
            alpha=0.95,
            linewidth=section_range_linewidth,
            solid_capstyle="round",
            clip_on=False,
        )
        axis.plot(
            (center + half_gap, right),
            (section_label_y, section_label_y),
            transform=transform,
            color=AXES_FRAME_COLOR,
            alpha=0.95,
            linewidth=section_range_linewidth,
            solid_capstyle="round",
            clip_on=False,
        )
        for edge in (left, right):
            axis.plot(
                (edge, edge),
                (
                    section_label_y - section_range_cap_height,
                    section_label_y + section_range_cap_height,
                ),
                transform=transform,
                color=AXES_FRAME_COLOR,
                alpha=0.95,
                linewidth=section_range_linewidth,
                solid_capstyle="round",
                clip_on=False,
            )
        if end < len(matrix.columns):
            axis.axvline(
                end - 0.5,
                color="#777777",
                linewidth=1.05,
                zorder=4,
            )


def render(
    split_name: str,
    datasets: tuple[str, ...],
    output_stem: str,
    methods: tuple[tuple[str, str, str], ...],
    input_path: Path | None,
    figure_width: float = 14.4,
    figure_height: float = 6.126,
    method_label_fontsize: float = 10.5,
    subgroup_label_fontsize: float = 10.5,
    dimension_label_fontsize: float = 11.0,
    section_label_fontsize: float = 12.0,
    dimension_label_y: float = 1.07,
    section_label_y: float = 1.15,
    dimension_range_gap: float = 0.30,
    dimension_range_inset: float = 0.10,
    dimension_range_linewidth: float = 0.7,
    dimension_range_cap_height: float = 0.009,
    section_range_gap: float = 0.18,
    section_range_inset: float = 0.12,
    section_range_linewidth: float = 0.9,
    section_range_cap_height: float = 0.012,
    colorbar_tick_fontsize: float = 10.0,
    leader_marker_cell_fraction: float = 0.8,
    leader_marker_linewidth: float = 1.5,
    cell_grid_linewidth: float = 0.7,
    cell_grid_alpha: float = 1.0,
    minimum_group_size: int = 2,
    indices: tuple[int, ...] = tuple(range(5)),
    matrix_axes_bounds: tuple[float, float, float, float] = (
        0.095,
        0.205,
        0.805,
        0.595,
    ),
    output_subdir: str | None = None,
    output_dir: Path | None = None,
    rows: Iterable[Mapping[str, object]] | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> tuple[Path, ...]:
    apply_paper_style()
    assignments = load_dataset_assignments(datasets)
    accuracy_runs = load_accuracy_runs(
        input_path, split_name, datasets, methods, indices=indices, rows=rows
    )
    matrix = compute_subgroup_rank_matrix(
        datasets,
        methods,
        accuracy_runs,
        assignments,
        minimum_group_size=minimum_group_size, indices=indices,
    )
    if not matrix.columns:
        raise ValueError("Subgroup rank matrix needs subgroups containing at least two datasets")

    figure = plt.figure(figsize=(figure_width, figure_height))
    axis = figure.add_axes(matrix_axes_bounds)
    _draw_matrix(
        figure,
        axis,
        matrix,
        matrix_axes_bounds=matrix_axes_bounds,
        method_label_fontsize=method_label_fontsize,
        subgroup_label_fontsize=subgroup_label_fontsize,
        cell_grid_linewidth=cell_grid_linewidth,
        cell_grid_alpha=cell_grid_alpha,
        colorbar_tick_fontsize=colorbar_tick_fontsize,
    )
    _draw_leader_markers(
        axis,
        matrix,
        figure_width=figure_width,
        figure_height=figure_height,
        matrix_axes_bounds=matrix_axes_bounds,
        leader_marker_cell_fraction=leader_marker_cell_fraction,
        leader_marker_linewidth=leader_marker_linewidth,
    )
    transform = blended_transform_factory(axis.transData, axis.transAxes)
    dimension_spans = _contiguous_spans(matrix.columns, "dimension_label")
    section_spans = _contiguous_spans(matrix.columns, "section")
    _draw_dimension_headers(
        axis,
        matrix,
        dimension_spans,
        transform,
        dimension_label_fontsize=dimension_label_fontsize,
        dimension_label_y=dimension_label_y,
        dimension_range_gap=dimension_range_gap,
        dimension_range_inset=dimension_range_inset,
        dimension_range_linewidth=dimension_range_linewidth,
        dimension_range_cap_height=dimension_range_cap_height,
    )
    _draw_section_headers(
        axis,
        matrix,
        section_spans,
        transform,
        section_label_fontsize=section_label_fontsize,
        section_label_y=section_label_y,
        section_range_gap=section_range_gap,
        section_range_inset=section_range_inset,
        section_range_linewidth=section_range_linewidth,
        section_range_cap_height=section_range_cap_height,
    )

    stem = str(Path(output_subdir) / output_stem) if output_subdir else output_stem
    paths = figure_paths(stem, output_dir=output_dir, formats=formats)
    save_paper_figure(figure, *paths, tight=False)
    plt.close(figure)
    return paths
