"""Render Elo bars and confidence intervals for model configurations."""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import ScaledTranslation

from .catalog import method_keys, display_name, family_label
from .style import (
    AXIS_LABEL_FONTSIZE,
    ELO_BAR_COLORS,
    ELO_BAR_EDGE_COLORS,
    ELO_BAR_EDGE_LINEWIDTH,
    ELO_CI_COLORS,
    ELO_DEFAULT_BAR_EDGECOLOR,
    ELO_DEFAULT_BAR_LINEWIDTH,
    ELO_DEFAULT_BAR_WHITE_OUTLINE_WIDTH,
    ELO_GRID_AND_FRAME_ALPHA,
    ELO_GRID_AND_FRAME_COLOR,
    ELO_IMPUTED_LINESTYLE,
    ELO_IMPUTED_LINEWIDTH,
    ELO_IMPUTED_WHITE_HALO,
    GRID_LINEWIDTH,
    METHOD_TICK_LABEL_COLOR,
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


DISPLAY_NAMES = {method: display_name(method) for method in DEFAULT_METHOD_KEYS}


CI_COLOR = "#555555"


CI_LINEWIDTH = 0.8


CI_ALPHA = 0.95


def bar_label(method: str) -> str:
    return DISPLAY_NAMES[method]


def _default_bar_outline():
    if ELO_DEFAULT_BAR_WHITE_OUTLINE_WIDTH <= 0:
        return []
    return [
        path_effects.Stroke(
            linewidth=ELO_DEFAULT_BAR_LINEWIDTH
            + 2 * ELO_DEFAULT_BAR_WHITE_OUTLINE_WIDTH,
            foreground="white",
        ),
        path_effects.Normal(),
    ]


def draw_bar(
    axis,
    x,
    point,
    *,
    width: float,
    color: str,
    zorder: int,
    show_imputed_pct: bool = False,
    imputed_pct_only: bool = False,
    imputed_label_fontsize: float = 15.0,
    show_imputed_outline: bool = True,
):
    imputed = point.imputed_pct > 0.0
    bar_group = "foundation" if point.family == "foundation" else point.variant
    edge_color = (
        ELO_DEFAULT_BAR_EDGECOLOR
        if bar_group == "default"
        else ELO_BAR_EDGE_COLORS[bar_group]
    )
    bars = axis.bar(
        x,
        point.elo_rating,
        width=width,
        color=color,
        edgecolor=edge_color,
        linewidth=(
            ELO_DEFAULT_BAR_LINEWIDTH
            if bar_group == "default"
            else ELO_BAR_EDGE_LINEWIDTH
        ),
        alpha=0.98,
        zorder=zorder,
    )
    if bar_group == "default":
        for bar in bars:
            bar.set_path_effects(_default_bar_outline())
    elif not imputed:
        bars[0]._elo_match_imputed_fill = True
    if imputed and show_imputed_outline:
        # A solid white separator keeps the family-colored dashes distinct
        # from the fill, including a Default bar nested inside Tuned.
        separator = axis.bar(
            x,
            point.elo_rating,
            width=width,
            color="none",
            edgecolor="white",
            linewidth=ELO_IMPUTED_LINEWIDTH + 2 * ELO_IMPUTED_WHITE_HALO,
            zorder=zorder + 0.1,
        )
        outline = axis.bar(
            x,
            point.elo_rating,
            width=width,
            color="none",
            edgecolor=edge_color,
            linewidth=ELO_IMPUTED_LINEWIDTH,
            linestyle=ELO_IMPUTED_LINESTYLE,
            zorder=zorder + 0.2,
        )
        for overlay in (*separator, *outline):
            overlay._elo_imputed_bar = bars[0]
    axis.errorbar(
        x,
        point.elo_rating,
        yerr=[
            [point.elo_rating - point.elo_ci95_low],
            [point.elo_ci95_high - point.elo_rating],
        ],
        fmt="none",
        ecolor=ELO_CI_COLORS[bar_group],
        elinewidth=CI_LINEWIDTH,
        capsize=0,
        alpha=CI_ALPHA,
        zorder=6,
    )
    if show_imputed_pct and imputed:
        label = f"{point.imputed_pct:.1f}%"
        if not imputed_pct_only:
            label += " Imputed"
        return axis.annotate(
            label,
            (x, point.elo_ci95_high),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=imputed_label_fontsize,
            fontweight="bold",
            color="#444444",
            clip_on=False,
            zorder=7,
        )
    return None


def inset_imputation_outlines(axis) -> None:
    """Match ordinary outer-bar fills to the imputed interior at final size."""
    inset = ELO_IMPUTED_LINEWIDTH / 2 * axis.figure.dpi / 72
    inverse = axis.transData.inverted()
    for overlay in axis.patches:
        if getattr(overlay, "_elo_match_imputed_fill", False):
            bounds = overlay.get_window_extent()
            fill_inset = (ELO_IMPUTED_LINEWIDTH + ELO_IMPUTED_WHITE_HALO) * axis.figure.dpi / 72
            left = inverse.transform((bounds.x0 + fill_inset, bounds.y0))[0]
            right = inverse.transform((bounds.x1 - fill_inset, bounds.y0))[0]
            overlay.set_x(left)
            overlay.set_width(right - left)
        bar = getattr(overlay, "_elo_imputed_bar", None)
        if bar is None:
            continue
        bounds = bar.get_window_extent()
        left, bottom = inverse.transform((bounds.x0 + inset, bounds.y0 + inset))
        right, top = inverse.transform((bounds.x1 - inset, bounds.y1 - inset))
        overlay.set_bounds(left, bottom, right - left, top - bottom)
        clip_bottom = max(bar.get_y(), axis.get_ylim()[0])
        clip_top = min(bar.get_y() + bar.get_height(), axis.get_ylim()[1])
        overlay.set_clip_path(Rectangle(
            (bar.get_x(), clip_bottom), bar.get_width(), clip_top - clip_bottom,
            transform=axis.transData,
        ))


def move_overlapping_imputation_labels(figure, axis, annotations) -> None:
    """Separate percentage labels and keep every label inside the axes box."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    placed_boxes = []
    padding_pixels = 4.0 * figure.dpi / 72.0

    for annotation in annotations:
        for _attempt in range(len(annotations)):
            box = annotation.get_window_extent(renderer).expanded(1.04, 1.12)
            collisions = [placed for placed in placed_boxes if box.overlaps(placed)]
            if not collisions:
                break
            required_bottom = max(placed.y1 for placed in collisions) + padding_pixels
            shift_points = (required_bottom - box.y0) * 72.0 / figure.dpi
            x_offset, y_offset = annotation.get_position()
            annotation.set_position((x_offset, y_offset + shift_points))
            figure.canvas.draw()
        placed_boxes.append(annotation.get_window_extent(renderer).expanded(1.04, 1.12))

    axis_box = axis.get_window_extent(renderer)
    inset_pixels = 3.0 * figure.dpi / 72.0
    for annotation in annotations:
        figure.canvas.draw()
        box = annotation.get_window_extent(renderer)
        dx_pixels = 0.0
        dy_pixels = 0.0
        if box.x0 < axis_box.x0 + inset_pixels:
            dx_pixels = axis_box.x0 + inset_pixels - box.x0
        elif box.x1 > axis_box.x1 - inset_pixels:
            dx_pixels = axis_box.x1 - inset_pixels - box.x1
        if box.y0 < axis_box.y0 + inset_pixels:
            dy_pixels = axis_box.y0 + inset_pixels - box.y0
        elif box.y1 > axis_box.y1 - inset_pixels:
            dy_pixels = axis_box.y1 - inset_pixels - box.y1
        if dx_pixels or dy_pixels:
            x_offset, y_offset = annotation.get_position()
            annotation.set_position(
                (
                    x_offset + dx_pixels * 72.0 / figure.dpi,
                    y_offset + dy_pixels * 72.0 / figure.dpi,
                )
            )


def _draw_method_bars(
    axis, by_method, ordered_methods, *, tuned_bar_width, default_bar_width,
    show_imputed_pct, imputed_pct_only, imputed_label_fontsize,
):
    """Draw configurations in method order and retain imputation annotations."""
    imputation_annotations = []
    for x, method in enumerate(ordered_methods):
        method_points = by_method[method]
        family = method_points[0].family
        if family == "foundation":
            if len(method_points) != 1 or method_points[0].variant != "canonical":
                raise RuntimeError(
                    f"Foundation method {method} must have one canonical Elo point"
                )
            annotation = draw_bar(
                axis,
                x,
                method_points[0],
                width=tuned_bar_width,
                color=ELO_BAR_COLORS["foundation"],
                zorder=2,
                show_imputed_pct=show_imputed_pct,
                imputed_pct_only=imputed_pct_only,
                imputed_label_fontsize=imputed_label_fontsize,
            )
            if annotation is not None:
                imputation_annotations.append(annotation)
            continue

        by_variant = {point.variant: point for point in method_points}
        if set(by_variant) == {"default"}:
            draw_bar(axis, x, by_variant["default"], width=tuned_bar_width,
                     color=ELO_BAR_COLORS["default"], zorder=2)
            continue
        if set(by_variant) == {"hp_tuned"}:
            annotation = draw_bar(
                axis, x, by_variant["hp_tuned"], width=tuned_bar_width,
                color=ELO_BAR_COLORS["hp_tuned"], zorder=2,
                show_imputed_pct=show_imputed_pct,
                imputed_pct_only=imputed_pct_only,
                imputed_label_fontsize=imputed_label_fontsize,
            )
            if annotation is not None:
                imputation_annotations.append(annotation)
            continue
        if set(by_variant) != {"default", "hp_tuned"}:
            raise RuntimeError(
                f"Supervised method {method} must have Default, Tuned, or both; "
                f"found {sorted(by_variant)}"
            )
        annotation = draw_bar(
            axis,
            x,
            by_variant["hp_tuned"],
            width=tuned_bar_width,
            color=ELO_BAR_COLORS["hp_tuned"],
            zorder=2,
            show_imputed_pct=show_imputed_pct,
            imputed_pct_only=imputed_pct_only,
            imputed_label_fontsize=imputed_label_fontsize,
        )
        if annotation is not None:
            imputation_annotations.append(annotation)
        draw_bar(
            axis,
            x,
            by_variant["default"],
            width=default_bar_width,
            color=ELO_BAR_COLORS["default"],
            zorder=3,
            show_imputed_pct=False,
            # A shared outer boundary represents two imputed configurations.
            show_imputed_outline=by_variant["hp_tuned"].imputed_pct <= 0.0,
        )

    return imputation_annotations


def _method_labels(by_method, ordered_methods, comparison_points, display_names):
    """Resolve display labels and optional movement in cohort rank."""
    names = {**DISPLAY_NAMES, **(display_names or {})}
    labels = [names.get(method, method) for method in ordered_methods]
    for index, method in enumerate(ordered_methods):
        coverage = []
        for point in sorted(by_method[method], key=lambda point: point.variant):
            success = getattr(point, "success_pct", None)
            if success is not None and (success < 100 or point.imputed_pct > 0):
                variant = {"default": "D ", "hp_tuned": "T ", "canonical": ""}[point.variant]
                coverage.append(f"{variant}S{success:.1f} / R{point.imputed_pct:.1f}")
        if coverage:
            labels[index] += "\n" + "\n".join(coverage)
    if comparison_points is not None:
        comparison_by_method = defaultdict(list)
        for point in comparison_points:
            comparison_by_method[point.method].append(point)
        if set(comparison_by_method) != set(by_method):
            raise RuntimeError("Elo rank-change cohorts contain different methods")

        current_ranked = sorted(
            by_method,
            key=lambda method: (
                -max(point.elo_rating for point in by_method[method]),
                method,
            ),
        )
        comparison_ranked = sorted(
            comparison_by_method,
            key=lambda method: (
                -max(point.elo_rating for point in comparison_by_method[method]),
                method,
            ),
        )
        current_positions = {
            method: position for position, method in enumerate(current_ranked, 1)
        }
        comparison_positions = {
            method: position for position, method in enumerate(comparison_ranked, 1)
        }
        labels = []
        for method in ordered_methods:
            movement = comparison_positions[method] - current_positions[method]
            if movement > 0:
                suffix = f"↑{movement}"
            elif movement < 0:
                suffix = f"↓{-movement}"
            else:
                suffix = "-"
            labels.append(f"{bar_label(method)} ({suffix})")

    return labels


def _configure_axes(
    axis, points, by_method, ordered_methods, labels, *, preferred_y_limits,
    category_edge_margin, method_label_rotation, method_label_fontsize,
    method_label_fontweight, method_label_pad, method_label_colors,
    foundation_method_label_fontweight,
):
    """Set Elo limits, method labels and the paper axes style."""
    lower = min(point.elo_ci95_low for point in points)
    upper = max(point.elo_ci95_high for point in points)
    data_span = max(upper - lower, 1.0)
    if preferred_y_limits is None:
        pad = max(20.0, 0.06 * data_span)
        y_min = 25.0 * int((lower - pad) // 25.0)
        y_max = 25.0 * math.ceil((upper + pad) / 25.0)
    else:
        y_min, y_max = preferred_y_limits
        y_min = min(y_min, 25.0 * math.floor(lower / 25.0))
        y_max = max(y_max, 25.0 * math.ceil(upper / 25.0))

    axis.set_xlim(
        -category_edge_margin,
        len(ordered_methods) - 1 + category_edge_margin,
    )
    axis.set_ylim(y_min, y_max)
    axis.set_xticks(range(len(ordered_methods)))
    axis.set_xticklabels(
        labels,
        rotation=method_label_rotation,
        rotation_mode="anchor",
        ha="right",
        va="top",
        fontsize=method_label_fontsize,
        fontweight=method_label_fontweight,
    )
    axis.tick_params(
        axis="x",
        direction="out",
        length=3.5,
        width=SPINE_LINEWIDTH,
        color=TICK_COLOR,
        labelcolor=TICK_COLOR,
        pad=method_label_pad,
    )
    for label, method in zip(axis.get_xticklabels(), ordered_methods):
        label.set_color(
            method_label_colors[method]
            if method_label_colors is not None
            else METHOD_TICK_LABEL_COLOR
        )
        if by_method[method][0].family == "foundation":
            label.set_fontweight(foundation_method_label_fontweight)
    axis.set_ylabel("Elo", fontsize=AXIS_LABEL_FONTSIZE)
    axis.tick_params(
        axis="y",
        labelsize=NUMERIC_TICK_LABEL_FONTSIZE,
        color=TICK_COLOR,
        labelcolor=TICK_COLOR,
    )
    axis.set_axisbelow(True)
    axis.grid(
        axis="y",
        color=ELO_GRID_AND_FRAME_COLOR,
        linewidth=GRID_LINEWIDTH,
        alpha=ELO_GRID_AND_FRAME_ALPHA,
    )
    axis.grid(axis="x", visible=False)
    finish_paper_axes(axis)


def _draw_legend(
    figure, axis, points, *, legend_left_inset, legend_top_inset,
    legend_fontsize, legend_outside, legend_borderpad, legend_handlelength,
    legend_handletextpad, legend_columnspacing, legend_frame_linewidth,
    show_legend,
):
    """Draw configuration, confidence interval and imputation legend handles."""
    legend_handles: list[object] = []
    legend_labels: list[str] = []
    if any(point.family == "foundation" for point in points):
        legend_handles.append(
            Patch(
                facecolor=ELO_BAR_COLORS["foundation"],
                edgecolor=ELO_BAR_EDGE_COLORS["foundation"],
                linewidth=ELO_BAR_EDGE_LINEWIDTH,
            )
        )
        legend_labels.append(family_label("foundation"))
    legend_handles.extend(
        (
            Patch(
                facecolor=ELO_BAR_COLORS["default"],
                edgecolor=ELO_DEFAULT_BAR_EDGECOLOR,
                linewidth=ELO_DEFAULT_BAR_LINEWIDTH,
                path_effects=_default_bar_outline(),
            ),
            Patch(
                facecolor=ELO_BAR_COLORS["hp_tuned"],
                edgecolor=ELO_BAR_EDGE_COLORS["hp_tuned"],
                linewidth=ELO_BAR_EDGE_LINEWIDTH,
            ),
        )
    )
    legend_labels.extend((f"Default {family_label('supervised')}",
                          f"Tuned {family_label('supervised')}"))
    legend_handles.append(
        axis.errorbar(
            [math.nan],
            [math.nan],
            yerr=[1.0],
            fmt="none",
            ecolor=CI_COLOR,
            elinewidth=CI_LINEWIDTH,
            capsize=0,
            alpha=CI_ALPHA,
        )
    )
    legend_labels.append("95% CI")
    if any(point.imputed_pct > 0.0 for point in points):
        legend_handles.append(
            Patch(
                facecolor="none",
                edgecolor="#A8ADAA",
                linewidth=ELO_IMPUTED_LINEWIDTH,
                linestyle=ELO_IMPUTED_LINESTYLE,
            )
        )
        legend_labels.append("Partially imputed")
    inside_legend_transform = axis.transAxes + ScaledTranslation(
        legend_left_inset * legend_fontsize / 72.0,
        -legend_top_inset * legend_fontsize / 72.0,
        figure.dpi_scale_trans,
    )
    status_legend = axis.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="lower center" if legend_outside else "upper left",
        bbox_to_anchor=(0.5, 1.02) if legend_outside else (0.0, 1.0),
        bbox_transform=axis.transAxes if legend_outside else inside_legend_transform,
        ncol=len(legend_labels),
        borderaxespad=legend_left_inset if legend_outside else 0.0,
        **paper_legend_style(
            fontsize=legend_fontsize,
            borderpad=legend_borderpad,
            handlelength=legend_handlelength,
            handletextpad=legend_handletextpad,
            columnspacing=legend_columnspacing,
        ),
    )
    finish_paper_legend(status_legend, frame_linewidth=legend_frame_linewidth)
    if not show_legend:
        status_legend.remove()



def render(
    points,
    output_stem: str,
    figure_height: float,
    comparison_points=None,
    method_label_fontsize: float = 15.0,
    legend_fontsize: float = 15.0,
    legend_borderpad: float = 0.4,
    show_imputed_pct: bool = False,
    imputed_pct_only: bool = False,
    imputed_label_fontsize: float = 15.0,
    method_label_colors: dict[str, str] | None = None,
    output_subdir: str | None = None,
    figure_width: float = 26.0,
    tuned_bar_width: float = 0.72,
    default_bar_width: float = 0.46,
    legend_outside: bool = False,
    show_legend: bool = True,
    method_label_rotation: float = 60.0,
    category_edge_margin: float = 0.65,
    method_label_fontweight: str = "medium",
    foundation_method_label_fontweight: str = "semibold",
    method_label_pad: float = 4.0,
    legend_left_inset: float = 0.45,
    legend_top_inset: float = 0.45,
    preferred_y_limits: tuple[float, float] | None = None,
    legend_handlelength: float = 0.8,
    legend_handletextpad: float = 0.4,
    legend_columnspacing: float = 0.8,
    legend_frame_linewidth: float = 0.6,
    output_dir: Path | None = None,
    display_names: dict[str, str] | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
    comparison_note: str | None = None,
) -> tuple[Path, ...]:
    apply_paper_style()
    by_method = defaultdict(list)
    for point in points:
        by_method[point.method].append(point)

    ordered_methods = sorted(
        by_method,
        key=lambda method: (
            max(point.elo_rating for point in by_method[method]),
            method,
        ),
    )
    figure, axis = plt.subplots(figsize=(figure_width, figure_height))

    imputation_annotations = _draw_method_bars(
        axis, by_method, ordered_methods, tuned_bar_width=tuned_bar_width,
        default_bar_width=default_bar_width, show_imputed_pct=show_imputed_pct,
        imputed_pct_only=imputed_pct_only,
        imputed_label_fontsize=imputed_label_fontsize,
    )
    labels = _method_labels(by_method, ordered_methods, comparison_points, display_names)
    _configure_axes(
        axis, points, by_method, ordered_methods, labels,
        preferred_y_limits=preferred_y_limits, category_edge_margin=category_edge_margin,
        method_label_rotation=method_label_rotation,
        method_label_fontsize=method_label_fontsize,
        method_label_fontweight=method_label_fontweight,
        method_label_pad=method_label_pad, method_label_colors=method_label_colors,
        foundation_method_label_fontweight=foundation_method_label_fontweight,
    )
    _draw_legend(
        figure, axis, points, legend_left_inset=legend_left_inset,
        legend_top_inset=legend_top_inset, legend_fontsize=legend_fontsize,
        legend_outside=legend_outside, legend_borderpad=legend_borderpad,
        legend_handlelength=legend_handlelength,
        legend_handletextpad=legend_handletextpad,
        legend_columnspacing=legend_columnspacing,
        legend_frame_linewidth=legend_frame_linewidth, show_legend=show_legend,
    )

    figure.tight_layout(pad=0.25, rect=(0, 0.12 if comparison_note else 0, 1, 1))
    if comparison_note:
        figure.text(0.5, 0.015, comparison_note, ha="center", va="bottom", fontsize=7.0, color=TICK_COLOR)
    inset_imputation_outlines(axis)
    move_overlapping_imputation_labels(figure, axis, imputation_annotations)
    stem = str(Path(output_subdir) / output_stem) if output_subdir and output_dir is None else output_stem
    paths = figure_paths(stem, output_dir=output_dir, formats=formats)
    save_paper_figure(figure, *paths, tight=False)
    plt.close(figure)
    return paths
