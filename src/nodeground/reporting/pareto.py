"""Render performance/resource frontiers, markers, axes and legends."""
from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath

from .catalog import display_name, family_label, presentation_for_method
from .label_layout import place_pareto_labels
from .pareto_data import ParetoPoint, load_pareto_points
from .style import (
    AXIS_LABEL_FONTSIZE,
    DOUBLE_COLUMN_WIDTH,
    GRID_LINEWIDTH,
    METHOD_EDGES,
    METHOD_FILLS,
    METHOD_LABEL_FONTSIZE,
    NUMERIC_TICK_LABEL_FONTSIZE,
    PARETO_AXES_BOX_ASPECT,
    PARETO_DATA_MARGIN_FRACTION,
    PARETO_EXPORT_PADDING_INCHES,
    PARETO_FRONTIER_LINE_ZORDER,
    PARETO_FRONTIER_LINEWIDTH,
    PARETO_FRONTIER_POINT_SIZE_SCALE,
    PARETO_FRONTIER_POINT_ZORDER,
    PARETO_FRONTIER_REGION_ZORDER,
    PARETO_FRONTIER_RENDERED_DASH_PATTERN,
    PARETO_IMPUTED_LEGEND_MARKER,
    PARETO_IMPUTED_LEGEND_SIZE,
    PARETO_IMPUTED_OUTLINE_CLEARANCE,
    PARETO_IMPUTED_OUTLINE_DASH_PATTERN,
    PARETO_IMPUTED_OUTLINE_LINEWIDTH,
    PARETO_LEGEND_ANCHOR,
    PARETO_LEGEND_BORDERPAD,
    PARETO_LEGEND_FONTSIZE,
    PARETO_LEGEND_MARKER_SIZES,
    PARETO_METHOD_LABEL_FONTWEIGHT,
    PARETO_NON_FRONTIER_POINT_SIZE_SCALE,
    PARETO_NON_FRONTIER_POINT_ZORDER,
    PARETO_OPTIMAL_CORNER_PADDING_POINTS,
    PARETO_OPTIMAL_EDGE_COLOR,
    PARETO_OPTIMAL_FACE_COLOR,
    PARETO_OPTIMAL_FONTSIZE,
    PARETO_OPTIMAL_FONTWEIGHT,
    PARETO_OPTIMAL_TEXT_COLOR,
    PARETO_POINT_ALPHA,
    PARETO_POINT_EDGE_COLOR,
    PARETO_POINT_SIZES,
    PARETO_POINT_WHITE_OUTLINE_WIDTH,
    PARETO_SIDE_LEGEND_GAP_PT,
    PARETO_SIDE_LEGEND_WIDTH_SCALE,
    PARETO_TUNED_PLUS_LINEWIDTH,
    PARETO_TUNED_PLUS_SIZE_SCALE,
    TICK_COLOR,
    apply_paper_style,
    finish_paper_axes,
    finish_paper_legend,
    figure_paths,
    paper_legend_style,
    pareto_method_label_path_effects,
    save_paper_figure,
)

PARETO_OVERHEAD_AXIS_NAMES = {
    "fit_seconds": "Mean fit-time overhead (log$_2$)",
    "prediction_seconds": "Mean prediction-time overhead (log$_2$)",
    "workflow_seconds": "Workflow cost / frozen reference (log$_2$)",
    "fit_peak_memory": "Mean fit peak-memory overhead (log$_2$)",
    "prediction_peak_memory": "Mean prediction peak-memory overhead (log$_2$)",
    "workflow_peak_memory": "Mean workflow peak-memory overhead (log$_2$)",
}


DEFAULT_METHOD_ORDER = (
    "appnp",
    "gat",
    "gatv2",
    "gcn",
    "gcn2",
    "gprgnn",
    "graphsage",
    "mlp",
    "nagphormer",
    "nodeformer",
    "polynormer",
    "sgc",
    "sgformer",
    "g2tfm",
    "graphany_arxiv",
    "graphpfn",
    "gvt",
    "node4all",
    "nodepfn",
    "fagcn",
    "linkx",
)


DISPLAY_NAMES = {method: display_name(method) for method in DEFAULT_METHOD_ORDER}


DEEMPHASIZED_METHOD_COLOR = "#C9CDD2"


def _method_family(method: str, family: str = "foundation") -> str:
    try:
        return presentation_for_method(method).family
    except KeyError:
        family_label(family)
        return family


def _figure7_static_point_color(method: str, *, on_frontier: bool, family: str = "foundation") -> str:
    """Encode non-frontier status and frontier method family."""
    if not on_frontier:
        return PARETO_NON_FRONTIER_FILL_COLOR
    if _method_family(method, family) == "supervised":
        return PARETO_FRONTIER_FILL_COLOR
    return PARETO_FRONTIER_FOUNDATION_FILL_COLOR


def _figure7_static_point_edge_color(method: str, *, on_frontier: bool, family: str = "foundation") -> str:
    if not on_frontier:
        return PARETO_NON_FRONTIER_EDGE_COLOR
    if _method_family(method, family) == "supervised":
        return PARETO_FRONTIER_EDGE_COLOR
    return PARETO_FRONTIER_FOUNDATION_EDGE_COLOR


def _figure7_static_label_color(method: str, *, on_frontier: bool, family: str = "foundation") -> str:
    if not on_frontier:
        return PARETO_NON_FRONTIER_LABEL_COLOR
    if _method_family(method, family) == "supervised":
        return PARETO_FRONTIER_LABEL_COLOR
    return PARETO_FRONTIER_FOUNDATION_LABEL_COLOR


def _pareto_point_marker(family: str, variant: str) -> str:
    """Encode Foundation identity and Supervised tuning state by marker shape."""
    if family == "foundation":
        return "D"
    return "oplus" if variant == "hp_tuned" else "o"


def _pareto_point_size(marker: str, *, on_frontier: bool) -> float:
    """Scale marker area by Pareto status without changing shape balance."""
    scale = (
        PARETO_FRONTIER_POINT_SIZE_SCALE
        if on_frontier
        else PARETO_NON_FRONTIER_POINT_SIZE_SCALE
    )
    return PARETO_POINT_SIZES[marker] * scale


PARETO_METHOD_COLORS = {
    method: METHOD_FILLS[presentation_for_method(method).family]
    for method in DEFAULT_METHOD_ORDER
}


PARETO_NON_FRONTIER_FILL_COLOR = "#BBC0C3"


PARETO_NON_FRONTIER_EDGE_COLOR = "#A8ADAA"


PARETO_NON_FRONTIER_LABEL_COLOR = "#9A9C99"


PARETO_FRONTIER_FILL_COLOR = METHOD_FILLS["supervised"]


PARETO_FRONTIER_EDGE_COLOR = METHOD_EDGES["supervised"]


PARETO_FRONTIER_LABEL_COLOR = PARETO_FRONTIER_EDGE_COLOR


PARETO_FRONTIER_FOUNDATION_FILL_COLOR = METHOD_FILLS["foundation"]


PARETO_FRONTIER_FOUNDATION_EDGE_COLOR = METHOD_EDGES["foundation"]


PARETO_FRONTIER_FOUNDATION_LABEL_COLOR = PARETO_FRONTIER_FOUNDATION_EDGE_COLOR


PARETO_FRONTIER_LINE_COLOR = "#6F7380"


PARETO_FRONTIER_REGION_COLOR = "#F1F2F4"


def _scatter_pareto_marker(
    axis: plt.Axes,
    x_values,
    y_values,
    *,
    size: float,
    marker: str | MarkerPath,
    fill_color: str,
    edge_color: str,
    edge_linewidth: float,
    zorder: float,
):
    """Draw a light-fill marker with a dark edge and outer white separator."""
    if isinstance(marker, str) and marker in {"x", "+"}:
        axis.scatter(
            x_values,
            y_values,
            s=size,
            marker=marker,
            color=PARETO_POINT_EDGE_COLOR,
            linewidths=edge_linewidth + 2.0 * PARETO_POINT_WHITE_OUTLINE_WIDTH,
            alpha=PARETO_POINT_ALPHA,
            zorder=zorder,
        )
        return axis.scatter(
            x_values,
            y_values,
            s=size,
            marker=marker,
            color=edge_color,
            linewidths=edge_linewidth,
            alpha=PARETO_POINT_ALPHA,
            zorder=zorder,
        )

    base_marker = "o" if marker == "oplus" else marker
    marker_diameter = math.sqrt(size)
    outer_size = (marker_diameter + 2.0 * PARETO_POINT_WHITE_OUTLINE_WIDTH) ** 2
    axis.scatter(
        x_values,
        y_values,
        s=outer_size,
        marker=base_marker,
        facecolors=PARETO_POINT_EDGE_COLOR,
        edgecolors=PARETO_POINT_EDGE_COLOR,
        linewidths=0.0,
        alpha=PARETO_POINT_ALPHA,
        zorder=zorder,
    )
    inner = axis.scatter(
        x_values,
        y_values,
        s=size,
        marker=base_marker,
        facecolors=fill_color,
        edgecolors=edge_color,
        linewidths=0.0,
        alpha=PARETO_POINT_ALPHA,
        zorder=zorder,
    )
    if marker == "oplus":
        axis.scatter(
            x_values,
            y_values,
            s=size * PARETO_TUNED_PLUS_SIZE_SCALE,
            marker="+",
            color="white",
            linewidths=PARETO_TUNED_PLUS_LINEWIDTH,
            alpha=PARETO_POINT_ALPHA,
            zorder=zorder,
        )
    return inner


def _scatter_imputed_outline(
    axis: plt.Axes,
    x_values,
    y_values,
    *,
    size: float,
    marker: str,
    edge_color: str,
    zorder: float,
):
    """Draw a white-separated, shape-matched imputation outline."""
    outline_linewidth = PARETO_IMPUTED_OUTLINE_LINEWIDTH
    outline_marker = "o" if marker == "oplus" else marker
    outline_size = (math.sqrt(size) + 2.0 * PARETO_IMPUTED_OUTLINE_CLEARANCE) ** 2
    axis.scatter(
        x_values,
        y_values,
        s=outline_size,
        marker=outline_marker,
        linewidths=(outline_linewidth + 2.0 * PARETO_POINT_WHITE_OUTLINE_WIDTH),
        zorder=zorder,
        facecolors="none",
        edgecolors=PARETO_POINT_EDGE_COLOR,
    )
    style = {
        "s": outline_size,
        "marker": outline_marker,
        "linewidths": outline_linewidth,
        "linestyle": (
            PARETO_IMPUTED_OUTLINE_DASH_PATTERN[0] / outline_linewidth,
            tuple(
                length / outline_linewidth
                for length in PARETO_IMPUTED_OUTLINE_DASH_PATTERN[1]
            ),
        ),
        "zorder": zorder,
        "facecolors": "none",
        "edgecolors": edge_color,
    }
    return axis.scatter(x_values, y_values, **style)


VARIANT_STYLE = {
    "default": {"marker": "o", "linestyle": "-", "label": f"Default {family_label('supervised')}"},
    "hp_tuned": {"marker": "s", "linestyle": "--", "label": f"Tuned {family_label('supervised')}"},
    "canonical": {"marker": "D", "linestyle": "-.", "label": family_label("foundation")},
}


def pareto_front(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """Return points not dominated when both MRO and Improvability are minimized."""
    frontier = []
    for point in points:
        dominated = any(
            other is not point
            and other.mro_log2 <= point.mro_log2
            and other.improvability_pct <= point.improvability_pct
            and (
                other.mro_log2 < point.mro_log2
                or other.improvability_pct < point.improvability_pct
            )
            for other in points
        )
        if not dominated:
            frontier.append(point)
    return sorted(frontier, key=lambda point: (point.mro_log2, point.improvability_pct))


def _compressed_linear_functions(lower: float, upper: float, factor: float = 0.20):
    """Return a reversible transform that shortens one empty linear interval."""
    interval = upper - lower
    compressed_interval = factor * interval
    removed_interval = interval - compressed_interval

    def compress(values):
        array = np.asarray(values, dtype=float)
        return np.where(
            array <= lower,
            array,
            np.where(
                array < upper,
                lower + factor * (array - lower),
                array - removed_interval,
            ),
        )

    def expand(values):
        array = np.asarray(values, dtype=float)
        compressed_upper = lower + compressed_interval
        return np.where(
            array <= lower,
            array,
            np.where(
                array < compressed_upper,
                lower + (array - lower) / factor,
                array + removed_interval,
            ),
        )

    return compress, expand


def _empty_mro_interval(points: list[ParetoPoint]) -> tuple[float, float] | None:
    """Choose one materially large empty interval for display-only compression."""
    values = sorted({point.mro_log2 for point in points})
    span = values[-1] - values[0]
    if span <= 0.0:
        return None
    gap, left, right = max(
        ((right - left, left, right) for left, right in itertools.pairwise(values)),
        key=lambda item: item[0],
    )
    if gap < 1.5 or gap < 0.22 * span:
        return None
    inset = 0.12 * gap
    return left + inset, right - inset


def _save_figure(
    figure: plt.Figure,
    output_stem: str,
    *,
    output_dir: Path | None = None,
    output_subdir: str | None = None,
    tight_padding: float = 0.025,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> tuple[Path, ...]:
    stem = str(Path(output_subdir) / output_stem) if output_subdir and output_dir is None else output_stem
    paths = figure_paths(stem, output_dir=output_dir, formats=formats)
    save_paper_figure(
        figure,
        *paths,
        tight_padding=tight_padding,
    )
    plt.close(figure)
    return paths


def _frontier_label(
    point: ParetoPoint,
    display_names: Mapping[str, str] = DISPLAY_NAMES,
) -> str:
    return display_names[point.method]


def _add_optimal_indicator(
    axis: plt.Axes,
    *,
    snap_to_corner: bool = False,
):
    indicator = axis.text(
        0.075,
        0.078,
        "Optimal",
        transform=axis.transAxes,
        ha="center",
        va="center",
        rotation=45,
        fontsize=PARETO_OPTIMAL_FONTSIZE,
        fontweight=PARETO_OPTIMAL_FONTWEIGHT,
        color=PARETO_OPTIMAL_TEXT_COLOR,
        bbox={
            "boxstyle": "larrow,pad=0.28",
            "facecolor": PARETO_OPTIMAL_FACE_COLOR,
            "edgecolor": PARETO_OPTIMAL_EDGE_COLOR,
            "linewidth": 0.7,
        },
        clip_on=False,
        zorder=6,
    )
    if snap_to_corner:
        figure = axis.get_figure()
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        indicator_box = indicator.get_bbox_patch().get_window_extent(renderer)
        axis_box = axis.get_window_extent(renderer)
        display_position = axis.transAxes.transform(indicator.get_position())
        corner_padding = PARETO_OPTIMAL_CORNER_PADDING_POINTS * figure.dpi / 72.0
        display_position += (
            axis_box.x0 + corner_padding - indicator_box.x0,
            axis_box.y0 + corner_padding - indicator_box.y0,
        )
        indicator.set_position(axis.transAxes.inverted().transform(display_position))
    return indicator


def _set_pareto_data_limits(
    axis: plt.Axes,
    points: list[tuple[float, float]],
) -> None:
    """Pad x and y method-value ranges by the same visual fraction."""
    if not points:
        raise ValueError("Pareto axis limits require at least one method point")

    x_values, y_values = zip(*points)

    def padded_limits(values: tuple[float, ...]) -> tuple[float, float]:
        lower = min(values)
        upper = max(values)
        span = upper - lower
        if math.isclose(span, 0.0):
            span = max(abs(lower), 1.0)
        padding = PARETO_DATA_MARGIN_FRACTION * span
        return lower - padding, upper + padding

    axis.set_xlim(*padded_limits(x_values))
    axis.set_ylim(*padded_limits(y_values))


def _figure7_method_legend(
    axis: plt.Axes,
    methods: tuple[str, ...] | None = None,
    *,
    method_colors: dict[str, str] | None = None,
    display_names: Mapping[str, str] = DISPLAY_NAMES,
    compact: bool = False,
    method_label_fontsize: float = 17.0,
) -> None:
    """Render the exact method panel used by Figure 7."""
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_facecolor("white")
    for spine in axis.spines.values():
        spine.set_color("#C5C5C5")
        spine.set_linewidth(1.0)
    axis.text(
        0.5,
        0.965,
        "Methods",
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=20,
    )
    if methods is None:
        methods = DEFAULT_METHOD_ORDER
    if method_colors is None:
        method_colors = PARETO_METHOD_COLORS
    if compact:
        position = axis.get_position()
        compact_height = min(
            position.height,
            (0.75 + 0.38 * len(methods)) / axis.figure.get_figheight(),
        )
        axis.set_position(
            [position.x0, position.y1 - compact_height, position.width, compact_height]
        )
        height_inches = compact_height * axis.figure.get_figheight()
        method_y_positions = [
            1.0 - (0.62 + 0.38 * index) / height_inches for index in range(len(methods))
        ]
    else:
        method_y_positions = np.linspace(0.90, 0.045, len(methods))
    for method, y_position in zip(methods, method_y_positions):
        axis.scatter(
            [0.13],
            [y_position],
            s=190,
            color=method_colors[method],
            edgecolor="#333333",
            linewidth=1.5,
            transform=axis.transAxes,
            clip_on=False,
            zorder=2,
        )
        axis.text(
            0.25,
            y_position,
            display_names[method],
            transform=axis.transAxes,
            ha="left",
            va="center",
            fontsize=method_label_fontsize,
        )


def _figure7_family_legend(
    axis: plt.Axes,
    family_colors: dict[str, str],
) -> None:
    """Render a compact two-color method-family panel for E2E-only figures."""
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_facecolor("white")
    for spine in axis.spines.values():
        spine.set_color("#C5C5C5")
        spine.set_linewidth(1.0)
    position = axis.get_position()
    compact_height = min(position.height, 1.75 / axis.figure.get_figheight())
    axis.set_position(
        [position.x0, position.y1 - compact_height, position.width, compact_height]
    )
    axis.text(
        0.5,
        0.84,
        "Method family",
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=18,
    )
    for family, y_position in zip(family_colors, (0.54, 0.23)):
        axis.scatter(
            [0.13],
            [y_position],
            s=190,
            color=family_colors[family],
            edgecolor="#333333",
            linewidth=1.5,
            transform=axis.transAxes,
            clip_on=False,
            zorder=2,
        )
        axis.text(
            0.25,
            y_position,
            family_label(family),
            transform=axis.transAxes,
            ha="left",
            va="center",
            fontsize=16,
        )


def _figure7_style_handles(
    *,
    include_imputed: bool = True,
    include_foundation: bool = True,
) -> list[Line2D]:
    """Return Figure 7's five style-legend handles in the same order."""
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="#333333",
            markeredgewidth=1.4,
            markersize=14,
            label=f"Default {family_label('supervised')}",
        ),
        Line2D(
            [],
            [],
            linestyle="--",
            color="#222222",
            linewidth=2.5,
            label="Pareto frontier",
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="#333333",
            markeredgewidth=1.4,
            markersize=14,
            label=family_label("foundation"),
        ),
        Line2D(
            [],
            [],
            marker="x",
            linestyle="none",
            color="#555555",
            markersize=14,
            markeredgewidth=2.8,
            label="Partially imputed",
        ),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="#333333",
            markeredgewidth=1.4,
            markersize=14,
            label=f"Tuned {family_label('supervised')}",
        ),
    ]
    if not include_imputed:
        handles = [
            handle for handle in handles if handle.get_label() != "Partially imputed"
        ]
    if not include_foundation:
        handles = [
            handle for handle in handles if handle.get_label() != family_label("foundation")
        ]
    return handles


def _figure7_integrated_family_legend(
    axis: plt.Axes,
    *,
    include_imputed: bool,
    outside: bool = False,
    outside_width: float | None = None,
    single_column: bool = False,
) -> None:
    """Show method-type shape and imputation status in one compact legend."""
    default_handle = axis.scatter(
        [],
        [],
        s=PARETO_LEGEND_MARKER_SIZES["o"] ** 2,
        marker="o",
        facecolors=PARETO_NON_FRONTIER_FILL_COLOR,
        edgecolors=PARETO_NON_FRONTIER_EDGE_COLOR,
        linewidths=1.0,
    )
    tuned_circle_handle = Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        markerfacecolor=PARETO_NON_FRONTIER_FILL_COLOR,
        markeredgecolor=PARETO_NON_FRONTIER_EDGE_COLOR,
        markeredgewidth=1.0,
        markersize=PARETO_LEGEND_MARKER_SIZES["oplus"],
    )
    tuned_plus_handle = Line2D(
        [],
        [],
        marker="+",
        linestyle="none",
        color="white",
        markeredgewidth=PARETO_TUNED_PLUS_LINEWIDTH,
        markersize=(
            PARETO_LEGEND_MARKER_SIZES["oplus"]
            * math.sqrt(PARETO_TUNED_PLUS_SIZE_SCALE)
        ),
    )
    tuned_handle = (tuned_circle_handle, tuned_plus_handle)
    foundation_handle = Line2D(
        [],
        [],
        marker="D",
        linestyle="none",
        markerfacecolor=PARETO_NON_FRONTIER_FILL_COLOR,
        markeredgecolor=PARETO_NON_FRONTIER_EDGE_COLOR,
        markeredgewidth=1.0,
        markersize=PARETO_LEGEND_MARKER_SIZES["D"],
    )
    imputed_handle = axis.scatter(
        [],
        [],
        s=PARETO_IMPUTED_LEGEND_SIZE,
        marker=PARETO_IMPUTED_LEGEND_MARKER,
        facecolors="none",
        edgecolors=PARETO_NON_FRONTIER_EDGE_COLOR,
        linewidths=1.0,
        linestyle=PARETO_IMPUTED_OUTLINE_DASH_PATTERN,
    )
    # Matplotlib fills multi-column legends column-first. This order produces
    # Default/Tuned on the first visual row and Foundation/Imputed on the second.
    shape_handles: list[object] = [default_handle, foundation_handle, tuned_handle]
    shape_labels = [f"Default {family_label('supervised')}", family_label("foundation"), f"Tuned {family_label('supervised')}"]
    if include_imputed:
        shape_handles.append(imputed_handle)
        shape_labels.append("Imputed")
    if outside:
        order = [0, 2, 1] + ([3] if include_imputed else [])
        shape_handles = [shape_handles[i] for i in order]
        shape_labels = [shape_labels[i] for i in order]
    elif single_column:
        order = [0, 2, 1] + ([3] if include_imputed else [])
        shape_handles = [shape_handles[i] for i in order]
        shape_labels = [shape_labels[i] for i in order]
    shape_legend = axis.legend(
        handles=shape_handles,
        labels=shape_labels,
        loc="upper left" if outside else "upper right",
        bbox_to_anchor=((1.025, 1, outside_width, 0) if outside_width is not None
                        else (1.025, 1) if outside else PARETO_LEGEND_ANCHOR),
        mode="expand" if outside_width is not None else None,
        ncol=1 if single_column or outside else 2,
        handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
        **paper_legend_style(
            fontsize=PARETO_LEGEND_FONTSIZE,
            borderpad=PARETO_LEGEND_BORDERPAD,
            **({"borderaxespad": 0} if outside else {}),
        ),
    )
    finish_paper_legend(shape_legend)


@dataclass(frozen=True)
class _ParetoRender:
    resource: str
    points: tuple[ParetoPoint, ...]
    frontier: tuple[ParetoPoint, ...]
    frontier_ids: frozenset[str]
    label_ids: frozenset[str]
    method_colors: Mapping[str, str]
    display_names: Mapping[str, str]
    method_families: Mapping[str, str] | None
    family_colors: Mapping[str, str] | None
    compress_empty_interval: bool
    highlight_frontier_and_foundation: bool
    integrated_family_style: bool
    method_color_legend: bool
    figure_width: float
    figure_height: float
    method_label_fontsize: float
    legend_single_column: bool = False


def _pareto_label_obstacle_points(
    render: _ParetoRender,
) -> list[tuple[float, float]]:
    """Keep static Pareto labels clear of frontier markers only."""
    points = render.points
    if render.integrated_family_style:
        points = tuple(
            point for point in points if point.config_id in render.frontier_ids
        )
    return [(point.mro_log2, point.improvability_pct) for point in points]


def _pareto_axes(render: _ParetoRender):
    figure = plt.figure(figsize=(render.figure_width, render.figure_height))
    if render.integrated_family_style:
        axis = figure.add_subplot(1, 1, 1)
        axis.set_box_aspect(PARETO_AXES_BOX_ASPECT)
        figure.subplots_adjust(left=0.105, right=0.985, bottom=0.14, top=0.985)
        if render.method_color_legend:
            axis.apply_aspect()
            bounds = axis.get_position()
            axis.set_box_aspect(PARETO_AXES_BOX_ASPECT / PARETO_SIDE_LEGEND_WIDTH_SCALE)
            axis.set_position([bounds.x0, bounds.y0,
                               bounds.width * PARETO_SIDE_LEGEND_WIDTH_SCALE, bounds.height])
        return figure, axis, None

    if render.method_families is not None:
        longest_name = max(
            len(family) for family in set(render.method_families.values())
        )
    else:
        longest_name = max(
            len(render.display_names[point.method]) for point in render.points
        )
    panel_width = min(2.0, max(1.0, longest_name / 10.0))
    grid = figure.add_gridspec(
        1,
        2,
        left=0.095,
        right=0.985,
        bottom=0.14,
        top=0.97,
        width_ratios=(5.15, panel_width),
        wspace=0.02,
    )
    return figure, figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])


def _draw_pareto_points(axis, render: _ParetoRender) -> None:
    points = render.points
    if render.integrated_family_style:
        points = tuple(
            sorted(
                points,
                key=lambda point: (
                    point.config_id in render.frontier_ids,
                    _method_family(point.method, point.family) != "supervised",
                ),
            )
        )

    for point in points:
        variant_style = VARIANT_STYLE[point.variant]
        on_frontier = point.config_id in render.frontier_ids
        explicitly_labeled = point.config_id in render.label_ids
        if render.integrated_family_style:
            family = _method_family(point.method, point.family)
            color = _figure7_static_point_color(point.method, on_frontier=on_frontier, family=point.family)
            if render.method_color_legend:
                color = render.method_colors[point.method]
            marker = _pareto_point_marker(family, point.variant)
            size = _pareto_point_size(marker, on_frontier=on_frontier)
        else:
            color = render.method_colors[point.method]
            marker = str(variant_style["marker"])
            size = 500 if explicitly_labeled else 360

        if (
            render.highlight_frontier_and_foundation
            and not render.integrated_family_style
        ):
            highlighted = on_frontier or point.family == "foundation"
            color = (
                PARETO_METHOD_COLORS[point.method]
                if highlighted
                else DEEMPHASIZED_METHOD_COLOR
            )

        if render.integrated_family_style:
            edge_color = _figure7_static_point_edge_color(
                point.method,
                on_frontier=on_frontier,
                family=point.family,
            )
            if render.method_color_legend:
                edge_color = color
            point_zorder = (
                PARETO_FRONTIER_POINT_ZORDER
                if on_frontier
                else PARETO_NON_FRONTIER_POINT_ZORDER
            )
            if point.imputed:
                _scatter_imputed_outline(
                    axis,
                    point.mro_log2,
                    point.improvability_pct,
                    size=size,
                    marker=marker,
                    edge_color=edge_color,
                    zorder=point_zorder,
                )
            _scatter_pareto_marker(
                axis,
                point.mro_log2,
                point.improvability_pct,
                size=size,
                marker=marker,
                fill_color=color,
                edge_color=edge_color,
                edge_linewidth=1.05 if explicitly_labeled else 0.85,
                zorder=point_zorder,
            )
            continue

        axis.scatter(
            point.mro_log2,
            point.improvability_pct,
            s=size,
            color=color,
            marker=marker,
            alpha=PARETO_POINT_ALPHA,
            edgecolor=PARETO_POINT_EDGE_COLOR,
            linewidth=3.4 if explicitly_labeled else 2.6,
            zorder=5 if explicitly_labeled else 4 if on_frontier else 3,
        )
        if point.imputed:
            axis.scatter(
                point.mro_log2,
                point.improvability_pct,
                s=260,
                color="#555555",
                marker="x",
                linewidth=2.8,
                zorder=5,
            )


def _annotate_pareto_frontier(axis, render: _ParetoRender) -> list[object]:
    points = list(render.frontier)
    annotated_ids = {point.config_id for point in points}
    points.extend(
        point
        for point in render.points
        if point.config_id in render.label_ids and point.config_id not in annotated_ids
    )
    annotations = []
    for point in points:
        annotation = axis.annotate(
            _frontier_label(point, render.display_names),
            (point.mro_log2, point.improvability_pct),
            xytext=(0, 7),
            textcoords="offset points",
            horizontalalignment="center",
            verticalalignment="bottom",
            fontsize=(
                METHOD_LABEL_FONTSIZE
                if render.integrated_family_style
                else render.method_label_fontsize
            ),
            fontweight=PARETO_METHOD_LABEL_FONTWEIGHT,
            color=(
                render.method_colors[point.method] if render.method_color_legend else
                _figure7_static_label_color(
                    point.method,
                    on_frontier=point.config_id in render.frontier_ids,
                    family=point.family,
                )
                if render.integrated_family_style
                else (
                    PARETO_FRONTIER_LABEL_COLOR
                    if point.config_id in render.frontier_ids
                    else PARETO_NON_FRONTIER_LABEL_COLOR
                )
            ),
            path_effects=pareto_method_label_path_effects(),
            annotation_clip=False,
            zorder=7,
        )
        annotation.set_gid(f"pareto-label:{point.config_id}")
        annotations.append(annotation)
    return annotations


def _draw_pareto_frontier(axis, frontier: tuple[ParetoPoint, ...]) -> None:
    _draw_pareto_frontier_values(
        axis,
        [(point.mro_log2, point.improvability_pct) for point in frontier],
    )


def _draw_pareto_frontier_values(
    axis: plt.Axes,
    frontier: list[tuple[float, float]],
    *,
    fill_region: bool = True,
) -> None:
    """Draw the neutral-violet step frontier and its pale lower envelope."""
    if len(frontier) <= 1:
        return
    x_limits = axis.get_xlim()
    y_limits = axis.get_ylim()
    ordered = sorted(frontier)
    x_values = [point[0] for point in ordered]
    y_values = [point[1] for point in ordered]
    extended_x = [*x_values, x_limits[1]]
    extended_y = [*y_values, y_values[-1]]
    fill_x = [x_limits[0], *extended_x]
    fill_y = [y_limits[1], *extended_y]
    dash_offset, dash_pattern = PARETO_FRONTIER_RENDERED_DASH_PATTERN
    frontier_dash_pattern = (
        dash_offset / PARETO_FRONTIER_LINEWIDTH,
        tuple(length / PARETO_FRONTIER_LINEWIDTH for length in dash_pattern),
    )
    if fill_region:
        axis.fill_between(
            fill_x,
            fill_y,
            y_limits[0],
            step="post",
            color=PARETO_FRONTIER_REGION_COLOR,
            alpha=1.0,
            zorder=PARETO_FRONTIER_REGION_ZORDER,
        )
    axis.step(
        extended_x,
        extended_y,
        where="post",
        color=PARETO_FRONTIER_LINE_COLOR,
        linestyle=frontier_dash_pattern,
        linewidth=PARETO_FRONTIER_LINEWIDTH,
        zorder=PARETO_FRONTIER_LINE_ZORDER,
    )
    axis.plot(
        [x_values[0], x_values[0]],
        [y_values[0], y_limits[1]],
        color=PARETO_FRONTIER_LINE_COLOR,
        linestyle=frontier_dash_pattern,
        linewidth=PARETO_FRONTIER_LINEWIDTH,
        zorder=PARETO_FRONTIER_LINE_ZORDER,
    )
    axis.set_xlim(x_limits)
    axis.set_ylim(y_limits)


def _configure_pareto_axis(axis, render: _ParetoRender) -> None:
    x_values = [point.mro_log2 for point in render.points]
    y_values = [point.improvability_pct for point in render.points]
    x_span = max(x_values) - min(x_values)
    compressed = (
        _empty_mro_interval(render.points) if render.compress_empty_interval else None
    )
    if compressed is not None:
        axis.set_xscale(
            "function",
            functions=_compressed_linear_functions(*compressed),
        )
    if render.integrated_family_style:
        _set_pareto_data_limits(axis, list(zip(x_values, y_values)))

    tick_step = 1.0 if x_span <= 8.0 else 2.0
    first_tick = math.ceil(min(x_values) / tick_step) * tick_step
    last_tick = math.floor(max(x_values) / tick_step) * tick_step
    ticks = list(np.arange(first_tick, last_tick + 0.5 * tick_step, tick_step))
    if compressed is not None:
        lower, upper = compressed
        ticks = [tick for tick in ticks if not lower < tick < upper]
    axis.set_xticks(ticks)
    axis.set_xlabel(
        (
            PARETO_OVERHEAD_AXIS_NAMES.get(render.resource, "Mean Overhead (log$_2$)")
            if render.integrated_family_style
            else "Mean Overhead (log$_2$)"
        ),
        fontsize=AXIS_LABEL_FONTSIZE,
    )
    axis.set_ylabel(
        "Mean Improvability (%)",
        fontsize=AXIS_LABEL_FONTSIZE,
    )
    axis.tick_params(
        axis="both",
        labelsize=NUMERIC_TICK_LABEL_FONTSIZE,
        color=TICK_COLOR,
        labelcolor=TICK_COLOR,
    )
    if not render.integrated_family_style:
        axis.margins(x=0.035, y=0.06)
        y_bottom, y_top = axis.get_ylim()
        y_range = y_top - y_bottom
        axis.set_ylim(y_bottom, y_top + 0.10 * y_range)

        if render.highlight_frontier_and_foundation:
            y_bottom, y_top = axis.get_ylim()
            frontier_floor = min(point.improvability_pct for point in render.frontier)
            minimum_fraction = 0.18
            actual_fraction = (frontier_floor - y_bottom) / (y_top - y_bottom)
            if actual_fraction < minimum_fraction:
                padded_bottom = (frontier_floor - minimum_fraction * y_top) / (
                    1.0 - minimum_fraction
                )
                axis.set_ylim(padded_bottom, y_top)

    _draw_pareto_frontier(axis, render.frontier)
    axis.set_axisbelow(True)
    axis.grid(
        which="both",
        color="#B8B8B8",
        linestyle="-",
        linewidth=GRID_LINEWIDTH,
        alpha=0.60,
    )
    if compressed is not None:
        lower, upper = compressed
        axis.text(
            (lower + upper) / 2.0,
            -0.013,
            "//",
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=9.0,
            fontweight="semibold",
            color="#555555",
            clip_on=False,
        )
    finish_paper_axes(axis)


def _pareto_methods(render: _ParetoRender) -> tuple[str, ...]:
    point_methods = {point.method for point in render.points}
    methods = tuple(
        method
        for method in DEFAULT_METHOD_ORDER
        if method in point_methods
    )
    methods += tuple(sorted(point_methods.difference(methods)))
    if not render.highlight_frontier_and_foundation:
        return methods
    highlighted = {
        point.method
        for point in render.points
        if point.config_id in render.frontier_ids or point.family == "foundation"
    }
    return tuple(method for method in methods if method in highlighted)


def _add_pareto_legends(axis, method_axis, render: _ParetoRender) -> None:
    if render.integrated_family_style:
        _figure7_integrated_family_legend(
            axis,
            include_imputed=any(point.imputed for point in render.points),
            outside=render.method_color_legend,
            single_column=render.legend_single_column,
        )
        if render.method_color_legend:
            shape_legend = axis.get_legend()
            axis.add_artist(shape_legend)
            axis.figure.canvas.draw()
            shape_bounds = shape_legend.get_window_extent()
            gap_px = PARETO_SIDE_LEGEND_GAP_PT * axis.figure.dpi / 72
            foundation_top = 1 - (shape_bounds.height + gap_px) / axis.get_window_extent().height
            methods = sorted({p.method for p in render.points},
                             key=lambda m: (render.method_colors[m] != "#000000", render.display_names[m]))
            families = {p.method: p.family for p in render.points}
            anchor_x = 1.025
            for title, is_foundation in ((family_label("foundation"), True), (family_label("supervised"), False)):
                grouped = [m for m in methods if (families[m] == "foundation") == is_foundation]
                if not grouped:
                    continue
                handles = [Line2D([], [], marker="D" if is_foundation else "o",
                                  linestyle="none", markersize=5,
                                  markeredgecolor="white", color=render.method_colors[m],
                                  label=render.display_names[m]) for m in grouped]
                legend = axis.legend(handles=handles, title=title,
                                     loc="upper left", bbox_to_anchor=(anchor_x, foundation_top if is_foundation else 1),
                                     borderaxespad=0, title_fontsize=8.5,
                                     **paper_legend_style(fontsize=8.5))
                finish_paper_legend(legend)
                legend.get_title().set_fontweight("bold")
                axis.add_artist(legend)
                axis.figure.canvas.draw()
                width = legend.get_window_extent().width
                if is_foundation:
                    legend.remove()
                    legend = axis.legend(
                        handles=handles, title=title, loc="upper left", mode="expand",
                        bbox_to_anchor=(anchor_x, foundation_top, width / axis.get_window_extent().width, 0),
                        borderaxespad=0, title_fontsize=8.5,
                        **paper_legend_style(fontsize=8.5),
                    )
                    finish_paper_legend(legend)
                    legend.get_title().set_fontweight("bold")
                    axis.add_artist(legend)
                    shape_legend.remove()
                    _figure7_integrated_family_legend(
                        axis, include_imputed=any(p.imputed for p in render.points),
                        outside=True, outside_width=width / axis.get_window_extent().width,
                    )
                    shape_legend = axis.get_legend()
                    axis.add_artist(shape_legend)
                anchor_x += (width + gap_px) / axis.get_window_extent().width
    elif render.method_families is not None:
        if render.family_colors is None:
            raise ValueError("family_colors is required with method_families")
        _figure7_family_legend(method_axis, render.family_colors)
    else:
        _figure7_method_legend(
            method_axis,
            _pareto_methods(render),
            method_colors=(
                PARETO_METHOD_COLORS
                if render.highlight_frontier_and_foundation
                else render.method_colors
            ),
            display_names=render.display_names,
            compact=render.highlight_frontier_and_foundation,
            method_label_fontsize=render.method_label_fontsize,
        )
    if render.integrated_family_style:
        return

    include_imputed = any(point.imputed for point in render.points)
    include_foundation = any(point.variant == "canonical" for point in render.points)
    style_handles = {
        handle.get_label(): handle
        for handle in _figure7_style_handles(
            include_imputed=include_imputed,
            include_foundation=include_foundation,
        )
    }
    if include_foundation:
        labels = [
            f"Default {family_label('supervised')}",
            "Pareto frontier",
            f"Tuned {family_label('supervised')}",
            family_label("foundation"),
        ]
        columns = 3
        if include_imputed:
            labels = [
                f"Default {family_label('supervised')}",
                "Pareto frontier",
                f"Tuned {family_label('supervised')}",
                "Partially imputed",
                family_label("foundation"),
            ]
    else:
        labels = [f"Default {family_label('supervised')}", "Pareto frontier", f"Tuned {family_label('supervised')}"]
        columns = 2
        if include_imputed:
            labels.append("Partially imputed")
    legend = axis.legend(
        handles=[style_handles[label] for label in labels],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        ncol=columns,
        **paper_legend_style(fontsize=15),
    )
    finish_paper_legend(legend)


def render_pareto(
    resource: str,
    label_ratio: str,
    output_stem: str,
    *,
    compress_empty_interval: bool = True,
    rows: Iterable[Mapping[str, object]] | None = None,
    pareto_path: Path | None = None,
    expected_count: int | None = None,
    highlight_frontier_and_foundation: bool = False,
    output_dir: Path | None = None,
    label_config_ids: set[str] | None = None,
    method_colors: dict[str, str] | None = None,
    display_names: Mapping[str, str] = DISPLAY_NAMES,
    method_families: dict[str, str] | None = None,
    family_colors: dict[str, str] | None = None,
    output_subdir: str | None = None,
    figure_width: float = DOUBLE_COLUMN_WIDTH,
    figure_height: float = 5.25,
    method_label_fontsize: float = METHOD_LABEL_FONTSIZE,
    integrated_family_style: bool = False,
    method_color_legend: bool = False,
    legend_single_column: bool = False,
    formats: tuple[str, ...] = ("png", "pdf"),
    comparison_note: str | None = None,
) -> tuple[Path, ...]:
    """Render Improvability versus MRO in Figure 7's visual grammar."""
    apply_paper_style()
    points = tuple(
        load_pareto_points(
            resource,
            label_ratio,
            rows=rows,
            pareto_path=pareto_path,
            expected_count=expected_count,
        )
    )
    frontier = tuple(pareto_front(list(points)))
    render = _ParetoRender(
        resource=resource,
        points=points,
        frontier=frontier,
        frontier_ids=frozenset(point.config_id for point in frontier),
        label_ids=frozenset(label_config_ids or ()),
        method_colors=method_colors or PARETO_METHOD_COLORS,
        display_names=display_names,
        method_families=method_families,
        family_colors=family_colors,
        compress_empty_interval=compress_empty_interval,
        highlight_frontier_and_foundation=highlight_frontier_and_foundation,
        integrated_family_style=integrated_family_style,
        method_color_legend=method_color_legend,
        figure_width=figure_width,
        figure_height=figure_height,
        method_label_fontsize=method_label_fontsize,
        legend_single_column=legend_single_column,
    )
    figure, axis, method_axis = _pareto_axes(render)
    _draw_pareto_points(axis, render)
    annotations = _annotate_pareto_frontier(axis, render)
    _configure_pareto_axis(axis, render)
    _add_pareto_legends(axis, method_axis, render)

    optimal_indicator = _add_optimal_indicator(
        axis,
        snap_to_corner=render.integrated_family_style,
    )
    if annotations:
        reserved_artists = [optimal_indicator]
        legend = axis.get_legend()
        if legend is not None:
            reserved_artists.append(legend)
        reserved_artists.extend(
            artist
            for artist in axis.artists
            if artist is not optimal_indicator and artist is not legend
        )
        place_pareto_labels(
            figure,
            axis,
            annotations,
            marker_points=_pareto_label_obstacle_points(render),
            reserved_artists=tuple(reserved_artists),
            marker_radius_points=6.4 if render.integrated_family_style else 11.0,
            allow_global_fallback=bool(label_config_ids),
        )
    if comparison_note:
        figure.canvas.draw()
        bottom = min(figure.get_tightbbox(figure.canvas.get_renderer()).y0, -0.14) - 0.08
        figure.text(0.5, bottom / figure.get_figheight(), comparison_note,
                    ha="center", va="top", fontsize=7.5, color=TICK_COLOR)
    return _save_figure(
        figure,
        output_stem,
        output_dir=output_dir,
        output_subdir=output_subdir,
        formats=formats,
        tight_padding=(
            PARETO_EXPORT_PADDING_INCHES if render.integrated_family_style else 0.025
        ),
    )
