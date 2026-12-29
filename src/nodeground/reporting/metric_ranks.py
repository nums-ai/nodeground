"""Rank per-dataset metric observations and render their summaries."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from nodeground.dataset_metadata import dataset_metadata

from .catalog import method_keys, display_name, presentation_for_method, presentations
from .style import (
    AXIS_LABEL_FONTSIZE,
    GRID_COLOR,
    GRID_LINEWIDTH,
    METHOD_FILLS,
    METHOD_LABEL_FONTSIZE,
    METHOD_LABEL_FONTWEIGHT,
    METHOD_TICK_LABEL_COLOR,
    METRIC_RANK_STYLE,
    NUMERIC_TICK_LABEL_FONTSIZE,
    SPINE_LINEWIDTH,
    TICK_COLOR,
    apply_paper_style,
    finish_paper_axes,
    finish_paper_legend,
    figure_paths,
    paper_legend_style,
    save_paper_figure,
)

DEFAULT_METHOD_KEYS = method_keys()


METHODS = tuple(display_name(method) for method in DEFAULT_METHOD_KEYS)


METRICS = {
    "multiclass": (
        ("accuracy_test", "Accuracy", True),
        ("macro_f1_test", "Macro-F1", True),
        ("cross_entropy_test", "Cross-entropy", False),
    ),
    "binary": (
        ("accuracy_test", "Accuracy", True),
        ("auroc_test", "AUROC", True),
        ("class1_precision_test", "Class-1 precision", True),
        ("binary_cross_entropy_test", "Binary cross-entropy", False),
    ),
}


PRIMARY_METRICS = {
    "multiclass": "accuracy_test",
    "binary": "auroc_test",
}


IQR_COLOR = METRIC_RANK_STYLE["iqr_color"]


MEAN_COLOR = "#6F7380"


def _average_ranks(
    values: dict[str, float], *, higher_is_better: bool
) -> dict[str, float]:
    ordered = sorted(
        values,
        key=lambda method: values[method],
        reverse=higher_is_better,
    )
    ranks: dict[str, float] = {}
    start = 0
    while start < len(ordered):
        stop = start + 1
        value = values[ordered[start]]
        while stop < len(ordered) and values[ordered[stop]] == value:
            stop += 1
        average_rank = (start + 1 + stop) / 2.0
        for method in ordered[start:stop]:
            ranks[method] = average_rank
        start = stop
    return ranks


def _load_ranks(
    task_type: str,
    *,
    input_path: Path | None,
    methods: tuple[str, ...],
    cohort_datasets: tuple[str, ...] | None,
    split_name: str,
    indices: tuple[int, ...] = tuple(range(5)),
    rows: Iterable[Mapping[str, object]] | None = None,
) -> tuple[list[str], dict[str, dict[str, list[float]]]]:
    metric_specs = METRICS[task_type]
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    datasets: set[str] = set()

    expected_dataset_set = set(cohort_datasets) if cohort_datasets is not None else None
    if rows is None and input_path is None:
        raise ValueError("Predictive rows or an input path are required")
    source = nullcontext(None) if rows is not None else input_path.open(newline="", encoding="utf-8")
    with source as handle:
        for row in rows if rows is not None else csv.DictReader(handle):
            if row["split"] != split_name or row["task_type"] != task_type:
                continue
            dataset = row["dataset"]
            method = row["method"]
            if expected_dataset_set is not None and dataset not in expected_dataset_set:
                continue
            if method not in methods:
                continue
            datasets.add(dataset)
            for metric, _title, _higher_is_better in metric_specs:
                values[(dataset, method, metric)].append(float(row[f"effective_{metric}"]))

    if expected_dataset_set is not None:
        class_counts = dataset_metadata().set_index("dataset")["num_classes"].astype(int).to_dict()
        missing_stats = sorted(expected_dataset_set - set(class_counts))
        if missing_stats:
            raise RuntimeError(f"Missing dataset statistics: {missing_stats}")
        expected_count = sum(
            (class_counts[dataset] == 2) == (task_type == "binary")
            for dataset in expected_dataset_set
        )
    else:
        expected_count = len(datasets)
    if len(datasets) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} {task_type} datasets, found {len(datasets)}"
        )

    dataset_order = sorted(datasets)
    rank_profiles = {
        metric: {method: [] for method in methods}
        for metric, _title, _higher_is_better in metric_specs
    }
    for dataset in dataset_order:
        for metric, _title, higher_is_better in metric_specs:
            dataset_values: dict[str, float] = {}
            for method in methods:
                repeats = values[(dataset, method, metric)]
                if len(repeats) != len(indices):
                    raise RuntimeError(
                        f"Expected {len(indices)} {metric} values for {dataset}/{method}, found {len(repeats)}"
                    )
                if not all(math.isfinite(value) for value in repeats):
                    raise RuntimeError(f"Non-finite {metric} for {dataset}/{method}")
                dataset_values[method] = mean(repeats)
            dataset_ranks = _average_ranks(
                dataset_values, higher_is_better=higher_is_better
            )
            for method in methods:
                rank_profiles[metric][method].append(dataset_ranks[method])
    return dataset_order, rank_profiles


def generate(
    *,
    task_type: str,
    output_stem: str,
    input_path: Path | None = None,
    methods: tuple[str, ...] = METHODS,
    cohort_datasets: tuple[str, ...] | None = None,
    split_name: str = "10/10/80",
    indices: tuple[int, ...] = tuple(range(5)),
    method_label_colors: dict[str, str] | None = None,
    output_subdir: str | None = None,
    output_dir: Path | None = None,
    primary_metric_only: bool = False,
    show_legend: bool = True,
    show_x_axis_title: bool = True,
    figure_width: float | None = None,
    figure_height: float = 12.2,
    fit_method_labels: bool = False,
    rows: Iterable[Mapping[str, object]] | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> tuple[Path, ...]:
    apply_paper_style()
    if task_type not in METRICS:
        raise ValueError(f"Unsupported task type: {task_type}")

    datasets, rank_profiles = _load_ranks(
        task_type,
        input_path=input_path,
        methods=methods,
        cohort_datasets=cohort_datasets,
        split_name=split_name, indices=indices, rows=rows,
    )
    primary_metric = PRIMARY_METRICS[task_type]
    metric_specs = (
        tuple(spec for spec in METRICS[task_type] if spec[0] == primary_metric)
        if primary_metric_only
        else METRICS[task_type]
    )
    ordering_ranks = rank_profiles[
        primary_metric if primary_metric_only else "accuracy_test"
    ]
    method_order = sorted(
        methods,
        key=lambda method: (mean(ordering_ranks[method]), methods.index(method)),
    )

    if figure_width is None:
        figure_width = (
            8.58 if primary_metric_only or task_type == "multiclass" else 11.44
        )
    panel_count = len(metric_specs)
    # Canonical all-metric views stay on one row; Binary-all is a 1×4 strip.
    column_count = panel_count
    row_count = math.ceil(panel_count / column_count)
    # Primary panels have their own canvas margins so the data axes match
    # one box in the 1×4 all-metric strip at final physical size.
    compact_single_panel = panel_count == 1
    isolated_primary_panel = (
        compact_single_panel and not show_legend and not show_x_axis_title
    )
    fig, axes_grid = plt.subplots(
        row_count,
        column_count,
        figsize=(figure_width, figure_height),
        sharey=True,
        squeeze=False,
    )
    axes = axes_grid.ravel()
    y_positions = np.arange(len(method_order), dtype=float)
    dataset_offsets = np.linspace(-0.18, 0.18, len(datasets))

    for panel_index, (ax, (metric, title, _higher_is_better)) in enumerate(
        zip(axes, metric_specs)
    ):
        for y, method in zip(y_positions, method_order):
            ranks = np.asarray(rank_profiles[metric][method], dtype=float)
            q1, q3 = np.percentile(ranks, [25, 75])
            mean_rank = float(np.mean(ranks))
            ax.scatter(
                ranks,
                y + dataset_offsets,
                s=METRIC_RANK_STYLE["raw_point_size"],
                color="#D4D4D4",
                alpha=1.0,
                linewidths=0,
                zorder=1,
            )
            ax.hlines(
                y,
                q1,
                q3,
                color=IQR_COLOR,
                linewidth=METRIC_RANK_STYLE["iqr_linewidth"],
                zorder=2,
            )
            is_foundation = (
                presentation_for_method(next(p.method for p in presentations() if p.display_name == method)).family == "foundation"
            )
            ax.scatter(
                mean_rank,
                y,
                s=20 if is_foundation else 30,
                marker="D" if is_foundation else "o",
                color=METHOD_FILLS["foundation" if is_foundation else "supervised"],
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
            )
        ax.set_title(
            title,
            fontsize=AXIS_LABEL_FONTSIZE,
            weight="medium",
            pad=3,
        )
        method_count = len(methods)
        ax.set_xlim(0.5, method_count + 0.5)
        rank_ticks = sorted({1, 5, 10, 15, method_count})
        ax.set_xticks([tick for tick in rank_ticks if tick <= method_count])
        ax.tick_params(
            axis="x",
            labelsize=NUMERIC_TICK_LABEL_FONTSIZE,
            width=SPINE_LINEWIDTH,
            length=3.5,
            color=TICK_COLOR,
            labelcolor=TICK_COLOR,
        )
        ax.grid(
            axis="x",
            color=GRID_COLOR,
            linestyle="-",
            linewidth=GRID_LINEWIDTH,
        )
        ax.set_axisbelow(True)
        finish_paper_axes(ax)
        if panel_index % column_count == 0:
            ax.set_yticks(y_positions)
            ax.set_yticklabels(
                method_order,
                fontsize=8.5 if compact_single_panel else METHOD_LABEL_FONTSIZE,
                weight=METHOD_LABEL_FONTWEIGHT,
            )
            ax.tick_params(
                axis="y",
                length=0,
                color=TICK_COLOR,
                labelcolor=TICK_COLOR,
                pad=4,
            )
            for label, method in zip(ax.get_yticklabels(), method_order):
                label.set_color(
                    method_label_colors[method]
                    if method_label_colors is not None
                    else METHOD_TICK_LABEL_COLOR
                )
        else:
            ax.tick_params(axis="y", labelleft=False, length=0)
        ax.set_ylim(len(method_order) - 0.5, -0.5)

    for axis in axes[panel_count:]:
        axis.set_visible(False)

    if show_legend:
        legend_handles = (
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color="#D4D4D4",
                markersize=3.0,
                label="Dataset rank",
            ),
            Line2D(
                [],
                [],
                color=IQR_COLOR,
                linewidth=METRIC_RANK_STYLE["iqr_linewidth"],
                label="IQR",
            ),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markerfacecolor=MEAN_COLOR,
                markeredgecolor="white",
                markersize=5.5,
                label="Mean rank",
            ),
        )
        legend = fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            alignment="center",
            ncol=1 if compact_single_panel else 3,
            **paper_legend_style(),
        )
        finish_paper_legend(legend)
    if show_x_axis_title:
        fig.supxlabel(
            (
                "Method rank\n(lower is better)"
                if compact_single_panel
                else "Within-dataset method rank (lower is better)"
            ),
            fontsize=AXIS_LABEL_FONTSIZE,
            y=0.02 if compact_single_panel else 0.012,
        )
    label_margin_inches = 0.90
    if fit_method_labels:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_margin_inches = max(
            label.get_window_extent(renderer).width for label in axes[0].get_yticklabels()
        ) / fig.dpi + 0.15
    fig.subplots_adjust(
        left=(
            METRIC_RANK_STYLE["primary_left"]
            if compact_single_panel
            else min(0.52, label_margin_inches / figure_width)
        ),
        right=METRIC_RANK_STYLE["right"],
        bottom=(
            0.13
            if compact_single_panel
            else METRIC_RANK_STYLE["footer_space_inches"] / figure_height
        )
        if show_x_axis_title
        else METRIC_RANK_STYLE["primary_bottom"] if isolated_primary_panel else 0.045,
        top=(
            0.83
            if compact_single_panel
            else 1 - METRIC_RANK_STYLE["header_space_inches"] / figure_height
        )
        if show_legend
        else METRIC_RANK_STYLE["primary_top"] if isolated_primary_panel else 0.96,
        wspace=METRIC_RANK_STYLE["wspace"],
        hspace=0.12,
    )

    stem = str(Path(output_subdir) / output_stem) if output_subdir else output_stem
    paths = figure_paths(stem, output_dir=output_dir, formats=formats)
    save_paper_figure(fig, *paths, tight=False, tight_height=True)
    plt.close(fig)
    return paths
