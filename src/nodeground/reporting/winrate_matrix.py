"""Render pairwise win-rate cells, annotations and model labels."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .style import (
    AXIS_LABEL_FONTSIZE,
    CELL_LABEL_FONTSIZE,
    MATRIX_METHOD_LABEL_COLOR,
    METHOD_LABEL_FONTWEIGHT,
    NUMERIC_TICK_LABEL_FONTSIZE,
    SPINE_LINEWIDTH,
    TICK_COLOR,
    TICK_LABEL_FONTSIZE,
    finish_paper_axes,
    PERFORMANCE_COLORS,
    WINRATE_STYLE,
    apply_paper_style,
    figure_paths,
    method_label_color,
    save_paper_figure,
)


WINNER_COLOR = "#FFD400"


def _color_method_ticklabels(labels: Sequence[plt.Text], methods: Sequence[str]) -> None:
    for label, _method in zip(labels, methods):
        label.set_color(MATRIX_METHOD_LABEL_COLOR)
        label.set_fontweight(METHOD_LABEL_FONTWEIGHT)


def _draw_matrix(
    figure: plt.Figure,
    axis: plt.Axes,
    matrix,
    *,
    cmap: str = "Blues_r",
    vmin: float | None = None,
    vmax: float | None = None,
    value_formatter: Callable[[float], str] | None = None,
    text_fontsize: float = CELL_LABEL_FONTSIZE,
    method_axis: str = "y",
    x_on_top: bool = True,
    x_rotation: float = 45.0,
    x_fontsize: float = TICK_LABEL_FONTSIZE,
    y_fontsize: float = TICK_LABEL_FONTSIZE,
    annotation_mask: np.ndarray | None = None,
    mark_column_best: str | None = None,
    show_colorbar: bool = False,
    colorbar_label: str | None = None,
) -> object:
    """Render a matrix using the shared paper fonts, grid, and winner marks."""
    values = matrix.to_numpy(dtype=float)
    image = axis.pcolormesh(
        np.arange(values.shape[1] + 1) - 0.5,
        np.arange(values.shape[0] + 1) - 0.5,
        np.ma.masked_invalid(values),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="flat",
        rasterized=False,
    )
    axis.set_ylim(values.shape[0] - 0.5, -0.5)
    rows = [str(value) for value in matrix.index]
    columns = [str(value) for value in matrix.columns]
    axis.set_xticks(range(len(columns)))
    axis.set_xticklabels(
        columns,
        rotation=x_rotation,
        ha="left" if x_rotation else "center",
        fontsize=x_fontsize,
        fontweight="semibold",
    )
    if x_on_top:
        axis.xaxis.tick_top()
        axis.xaxis.set_label_position("top")
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels(rows, fontsize=y_fontsize, fontweight="semibold")
    axis.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    axis.grid(which="minor", color="white", linestyle="-", linewidth=0.30)
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.tick_params(
        axis="x",
        which="major",
        length=3.5,
        width=SPINE_LINEWIDTH,
        color=TICK_COLOR,
        labelcolor=TICK_COLOR,
        pad=4,
    )
    axis.tick_params(
        axis="y",
        which="major",
        length=0,
        color=TICK_COLOR,
        labelcolor=TICK_COLOR,
        pad=4,
    )
    if method_axis == "y":
        _color_method_ticklabels(axis.get_yticklabels(), rows)
    elif method_axis == "x":
        _color_method_ticklabels(axis.get_xticklabels(), columns)
    elif method_axis == "both":
        _color_method_ticklabels(axis.get_yticklabels(), rows)
        _color_method_ticklabels(axis.get_xticklabels(), columns)
    finish_paper_axes(axis)

    if value_formatter is not None:
        if annotation_mask is not None and annotation_mask.shape != values.shape:
            raise ValueError("annotation_mask must match the matrix shape")
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                if not np.isfinite(value) or (
                    annotation_mask is not None and not annotation_mask[row, column]
                ):
                    continue
                rgba = image.cmap(image.norm(value))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                axis.text(
                    column,
                    row,
                    value_formatter(float(value)),
                    ha="center",
                    va="center",
                    fontsize=text_fontsize,
                    fontweight="semibold",
                    color="white" if luminance < 0.52 else "#161616",
                    zorder=3,
                )

    if mark_column_best is not None:
        for column in range(values.shape[1]):
            candidates = values[:, column]
            best = (
                np.nanmin(candidates)
                if mark_column_best == "min"
                else np.nanmax(candidates)
            )
            winners = np.flatnonzero(np.isclose(candidates, best, equal_nan=False))
            axis.scatter(
                np.full(len(winners), column),
                winners,
                s=32,
                facecolors="none",
                edgecolors=WINNER_COLOR,
                linewidths=1.15,
                zorder=4,
            )

    if show_colorbar:
        colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.03)
        colorbar.solids.set_rasterized(False)
        colorbar.solids.set_edgecolor("face")
        if colorbar_label:
            colorbar.set_label(
                colorbar_label,
                fontsize=AXIS_LABEL_FONTSIZE,
                fontweight="medium",
            )
        colorbar.ax.tick_params(
            labelsize=NUMERIC_TICK_LABEL_FONTSIZE,
            color=TICK_COLOR,
            labelcolor=TICK_COLOR,
        )
    return image



def render_winrate_matrix(
    rows: list[dict[str, object]],
    png_path: Path,
    pdf_path: Path,
    *,
    fit_method_labels: bool = False,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> tuple[Path, ...]:
    """Render with the Appendix A3 matrix palette and label geometry."""
    apply_paper_style()
    labels = [str(row["method"]) for row in rows]
    matrix = pd.DataFrame(
        [
            [
                np.nan if row.get(label) in (None, "") else float(row[label])
                for label in labels
            ]
            for row in rows
        ],
        index=labels,
        columns=labels,
    )
    figure, axis = plt.subplots(
        figsize=(
            max(WINRATE_STYLE["figure_width"], 0.32 * len(labels))
            if fit_method_labels else WINRATE_STYLE["figure_width"],
            max(WINRATE_STYLE["figure_height"], 0.32 * len(labels))
            if fit_method_labels else WINRATE_STYLE["figure_height"],
        )
    )
    annotation_mask = ~np.eye(len(matrix), dtype=bool)
    _draw_matrix(
        figure,
        axis,
        matrix,
        cmap=LinearSegmentedColormap.from_list(
            "win-rate",
            (
                PERFORMANCE_COLORS["worse"],
                PERFORMANCE_COLORS["average"],
                PERFORMANCE_COLORS["better"],
            ),
        ),
        vmin=0,
        vmax=100,
        value_formatter=lambda value: f"{value:.0f}",
        text_fontsize=WINRATE_STYLE["cell_label_fontsize"],
        method_axis="both",
        show_colorbar=True,
        colorbar_label="Row-method win rate (%)",
        x_rotation=WINRATE_STYLE["x_rotation"],
        x_fontsize=WINRATE_STYLE["x_method_fontsize"],
        y_fontsize=WINRATE_STYLE["y_method_fontsize"],
        annotation_mask=annotation_mask,
    )
    for tick_label in (*axis.get_xticklabels(), *axis.get_yticklabels()):
        tick_label.set_color(method_label_color(tick_label.get_text()))
    figure.subplots_adjust(left=0.14, right=0.92, bottom=0.025, top=0.80)
    # Keep explicit destinations supported while validating the shared formats.
    selected = figure_paths("winrate", formats=formats)
    destinations = {"png": png_path, "pdf": pdf_path}
    paths = tuple(destinations[path.suffix[1:]] for path in selected)
    save_paper_figure(figure, *paths, tight=fit_method_labels,
                      tight_height=not fit_method_labels)
    plt.close(figure)
    return paths
