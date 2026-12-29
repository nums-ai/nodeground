"""Render primary-metric subgroup ranks as a radar figure."""
from __future__ import annotations

import colorsys
import csv
from collections.abc import Iterable, Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from nodeground.dataset_metadata import load_dataset_assignments

from . import palette
from .style import (
    AXES_FRAME_COLOR,
    apply_paper_style,
    finish_paper_legend,
    figure_paths,
    paper_legend_style,
    save_paper_figure,
)
from .subgroup_rank_matrix import (
    _contiguous_spans,
    compute_subgroup_rank_matrix,
    load_primary_runs,
)

RADAR_STYLE = {
    "size": 6.97,
    "label_size": 14.5,
    "count_size": 12.0,
    "group_size": 16.0,
    "legend_size": 13.5,
    "line_width": 2.2,
    "marker_size": 8.0,
    "fill_alpha": 0.055,
    "label_radius": 22.2,
    "label_offset": 0.72,
    "arc_radius": 24.4,
    "group_radius": 25.8,
    "rank_max": 15,
    "data_radius": 20,
}


_blue_h, _blue_l, _blue_s = colorsys.rgb_to_hls(*to_rgb(palette.BLUE))


COLORS = (
    palette.BLUE,
    colorsys.hls_to_rgb(_blue_h, _blue_l, _blue_s * 0.35),
    palette.ORANGE,
)


VISUALLY_ASCENDING_DIMENSIONS = frozenset(
    {"homophily", "features", "feature_sparsity"}
)


def _radar_column_indices(columns) -> list[int]:
    """Order lower-left arcs so their labels read low-to-high on the page."""
    available = [
        index
        for index, column in enumerate(columns)
        if column.dimension_key != "feature_alignment"
    ]
    ordered: list[int] = []
    start = 0
    while start < len(available):
        dimension = columns[available[start]].dimension_key
        stop = start + 1
        while (
            stop < len(available)
            and columns[available[stop]].dimension_key == dimension
        ):
            stop += 1
        group = available[start:stop]
        if dimension in VISUALLY_ASCENDING_DIMENSIONS:
            group.reverse()
        ordered.extend(group)
        start = stop
    return ordered


def render(
    *,
    split_name: str,
    datasets: tuple[str, ...],
    methods: tuple[tuple[str, str, str], ...],
    input_path: Path | None,
    output_dir: Path,
    selected_methods: tuple[str, ...],
    indices: tuple[int, ...] = tuple(range(5)),
    rows: Iterable[Mapping[str, object]] | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
    export_data: bool = False,
) -> tuple[Path, ...]:
    """Render one split while ranking binary and multiclass tasks by their primary metric."""
    if not selected_methods or len(selected_methods) != len(set(selected_methods)):
        raise ValueError("Select one or more distinct methods for the subgroup radar")
    available = {display for display, _family, _method in methods}
    missing = sorted(set(selected_methods) - available)
    if missing:
        raise ValueError(f"Selected subgroup-radar methods are absent: {missing}")
    apply_paper_style()
    assignments = load_dataset_assignments(datasets)
    matrix = compute_subgroup_rank_matrix(
        datasets,
        methods,
        load_primary_runs(input_path, split_name, datasets, methods, indices=indices, rows=rows),
        assignments, indices=indices,
    )
    column_indices = _radar_column_indices(matrix.columns)
    data_column_indices = sorted(column_indices)
    columns = tuple(matrix.columns[index] for index in column_indices)
    count = len(columns)
    if not count:
        raise ValueError("Subgroup radar needs subgroups containing at least two datasets")
    angles = np.arange(count) * 2 * np.pi / count
    closed_angles = np.r_[angles, angles[0]]
    rank_max = max(RADAR_STYLE["rank_max"], int(np.ceil(max(matrix.mean_ranks[matrix.method_order.index(m)].max() for m in selected_methods))))
    radial_scale = RADAR_STYLE["data_radius"] / (rank_max - 1)

    figure, axis = plt.subplots(
        figsize=(RADAR_STYLE["size"], RADAR_STYLE["size"]),
        subplot_kw={"projection": "polar"},
    )
    figure.subplots_adjust(left=0.15, right=0.85, bottom=0.18, top=0.88)
    axis.set_theta_offset(np.pi / 2)
    axis.set_theta_direction(-1)
    axis.set_ylim(0, RADAR_STYLE["data_radius"])
    axis.set_xticks(angles, [""] * count)
    ticks = tuple(sorted({rank_max, 10, 5, 1}, reverse=True))
    axis.set_yticks(
        [(rank_max - rank) * radial_scale for rank in ticks],
        [str(rank) for rank in ticks],
    )
    axis.set_rlabel_position(352.5)
    axis.tick_params(axis="y", labelsize=8, colors="#555555")
    axis.grid(color=AXES_FRAME_COLOR, linewidth=0.6, linestyle=":", alpha=0.7)
    axis.spines["polar"].set_color(AXES_FRAME_COLOR)
    axis.spines["polar"].set_linewidth(0.65)

    selected_indices = [matrix.method_order.index(name) for name in selected_methods]
    for index, (method, row_index) in enumerate(
        zip(selected_methods, selected_indices)
    ):
        ranks = matrix.mean_ranks[row_index, column_indices]
        if np.any(ranks > rank_max):
            raise ValueError(
                f"{split_name}/{method}: rank exceeds displayed maximum {rank_max}"
            )
        radius = (rank_max - ranks) * radial_scale
        color = COLORS[index] if index < len(COLORS) else plt.get_cmap("tab20")((index - 3) % 20)
        axis.plot(
            closed_angles,
            np.r_[radius, radius[0]],
            color=color,
            linewidth=RADAR_STYLE["line_width"],
            marker="o",
            markersize=RADAR_STYLE["marker_size"],
            markeredgecolor="white",
            markeredgewidth=0.6,
            linestyle="-",
            label=method,
            zorder=3 + index,
        )
        axis.fill(
            closed_angles,
            np.r_[radius, radius[0]],
            color=color,
            alpha=RADAR_STYLE["fill_alpha"],
            zorder=2,
        )

    for angle, column in zip(angles, columns):
        degrees = np.degrees(angle)
        rotation = -degrees if degrees <= 90 or degrees >= 270 else 180 - degrees
        offset = RADAR_STYLE["label_offset"] * (
            1 if degrees <= 90 or degrees >= 270 else -1
        )
        if (column.dimension_key, column.label) in {
            ("targets", "Binary"),
            ("average_degree", "High"),
        }:
            rotation += 180
            offset = -offset
        display_label = "Medium" if column.label == "Intermediate" else column.label
        axis.text(
            angle,
            RADAR_STYLE["label_radius"] + offset,
            display_label,
            ha="center",
            va="center",
            rotation=rotation,
            rotation_mode="anchor",
            fontsize=RADAR_STYLE["label_size"],
            fontweight="regular",
            clip_on=False,
        )
        axis.text(
            angle,
            RADAR_STYLE["label_radius"] - offset,
            f"N={len(column.datasets)}",
            ha="center",
            va="center",
            rotation=rotation,
            rotation_mode="anchor",
            fontsize=RADAR_STYLE["count_size"],
            clip_on=False,
        )

    for label, start, stop in _contiguous_spans(columns, "dimension_label"):
        begin = angles[start] - np.pi / count * 0.72
        end = angles[stop - 1] + np.pi / count * 0.72
        arc = np.linspace(begin, end, 80)
        axis.plot(
            arc,
            np.full_like(arc, RADAR_STYLE["arc_radius"]),
            color=AXES_FRAME_COLOR,
            linewidth=0.8,
            clip_on=False,
        )
        center = (begin + end) / 2
        degrees = np.degrees(center) % 360
        rotation = -degrees if degrees <= 90 or degrees >= 270 else 180 - degrees
        axis.text(
            center,
            RADAR_STYLE["group_radius"],
            label.replace("\n", " "),
            ha="center",
            va="center",
            rotation=rotation,
            rotation_mode="anchor",
            fontsize=RADAR_STYLE["group_size"],
            fontweight="medium",
            clip_on=False,
        )

    legend = figure.legend(
        *axis.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=min(4, len(selected_methods)),
        **paper_legend_style(
            handlelength=2,
            fontsize=RADAR_STYLE["legend_size"],
        ),
    )
    finish_paper_legend(legend)

    paths = figure_paths("subgroup-rank-radar", output_dir=output_dir, formats=formats)
    save_paper_figure(figure, *paths)
    plt.close(figure)
    if not export_data:
        return paths
    data_path = output_dir / "subgroup-rank-radar.csv"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    with data_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["method", "dimension", "subgroup", "n_datasets", "mean_primary_rank"]
        )
        for method, row_index in zip(selected_methods, selected_indices):
            for column_index in data_column_indices:
                column = matrix.columns[column_index]
                writer.writerow(
                    [
                        method,
                        column.dimension_key,
                        column.label,
                        len(column.datasets),
                        matrix.mean_ranks[row_index, column_index],
                    ]
                )
    return (*paths, data_path)
