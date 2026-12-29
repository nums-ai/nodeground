"""Shared figure typography, colors, legends and output geometry."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import matplotlib
from matplotlib import font_manager, patheffects
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.transforms import Bbox

from . import palette

for _face in ("Regular", "Medium", "Italic", "Bold", "BoldItalic"):
    font_manager.fontManager.addfont(Path(__file__).resolve().parent / "assets" / "fonts" / f"Roboto-{_face}.ttf")

MM_PER_INCH = 25.4


DOUBLE_COLUMN_WIDTH = 178.0 / MM_PER_INCH


LOCKED_MAIN_FIGURE_WIDTH = 7.2


MAIN_DPI = 300


FONT_FAMILY = "Roboto"


FONT_SANS_SERIF = ("Roboto",)


AXIS_LABEL_FONTSIZE = 9.5


AXIS_LABEL_PAD = 2.0


TICK_LABEL_FONTSIZE = 9.5


NUMERIC_TICK_LABEL_FONTSIZE = 8.0


METHOD_LABEL_FONTSIZE = 9.5


LEGEND_FONTSIZE = 8.5


PANEL_LABEL_FONTSIZE = 11.0


CELL_LABEL_FONTSIZE = 6.5


GRID_LINEWIDTH = 0.72


SPINE_LINEWIDTH = 0.8


GRID_COLOR = "#B8B8B8"


AXES_FRAME_COLOR = "#B8B8B8"


AXES_FRAME_ALPHA = 0.60


TICK_COLOR = "#666666"


METHOD_TICK_LABEL_COLOR = "#000000"


TEXT_COLOR = "#222222"


LEGEND_BORDERPAD = 0.35


LEGEND_HANDLELENGTH = 0.8


LEGEND_HANDLETEXTPAD = 0.4


LEGEND_COLUMNSPACING = 0.8


LEGEND_LABELSPACING = 0.5


LEGEND_FRAME_LINEWIDTH = 0.6


METHOD_FILLS = {"supervised": palette.BLUE, "foundation": palette.ORANGE}


METHOD_EDGES = METHOD_FILLS.copy()


METHOD_LABEL_FONTWEIGHT = "medium"


PERFORMANCE_COLORS = {
    "better": palette.BLUE,
    "average": palette.NEUTRAL,
    "worse": palette.ORANGE,
}


MATRIX_METHOD_LABEL_COLOR = TEXT_COLOR


def method_label_color(method: str) -> str:
    """Resolve either a method key or display name to its paper family color."""
    from .catalog import presentations
    for entry in presentations():
        if method == entry.method or method == entry.display_name:
            return METHOD_EDGES[entry.family]
    return METHOD_TICK_LABEL_COLOR


ELO_BAR_COLORS = {
    "foundation": METHOD_FILLS["foundation"],
    "default": palette.PALE_BLUE,
    "hp_tuned": METHOD_FILLS["supervised"],
}


ELO_BAR_EDGE_COLORS = {
    "foundation": METHOD_EDGES["foundation"],
    "hp_tuned": METHOD_EDGES["supervised"],
}


ELO_BAR_EDGE_LINEWIDTH = 0.0


ELO_GRID_AND_FRAME_COLOR = AXES_FRAME_COLOR


ELO_GRID_AND_FRAME_ALPHA = AXES_FRAME_ALPHA


LEGEND_FRAME_COLOR = AXES_FRAME_COLOR


LEGEND_FRAME_ALPHA = AXES_FRAME_ALPHA


LEGEND_CORNER_ROUNDING = 0.20


PAPER_LEGEND_STYLE = {
    "frameon": True,
    "fancybox": True,
    "framealpha": 1.0,
    "facecolor": "white",
    "edgecolor": LEGEND_FRAME_COLOR,
    "fontsize": LEGEND_FONTSIZE,
    "borderpad": LEGEND_BORDERPAD,
    "handlelength": LEGEND_HANDLELENGTH,
    "handletextpad": LEGEND_HANDLETEXTPAD,
    "columnspacing": LEGEND_COLUMNSPACING,
    "labelspacing": LEGEND_LABELSPACING,
}


PAPER_RC = {
    "font.family": FONT_FAMILY,
    "font.sans-serif": list(FONT_SANS_SERIF),
    "font.size": TICK_LABEL_FONTSIZE,
    "axes.labelsize": AXIS_LABEL_FONTSIZE,
    "axes.labelweight": "regular",
    "axes.labelpad": AXIS_LABEL_PAD,
    "axes.titlesize": PANEL_LABEL_FONTSIZE,
    "axes.titleweight": "semibold",
    "axes.edgecolor": to_rgba(AXES_FRAME_COLOR, AXES_FRAME_ALPHA),
    "axes.linewidth": SPINE_LINEWIDTH,
    "axes.axisbelow": True,
    "xtick.labelsize": NUMERIC_TICK_LABEL_FONTSIZE,
    "ytick.labelsize": NUMERIC_TICK_LABEL_FONTSIZE,
    "xtick.color": TICK_COLOR,
    "ytick.color": TICK_COLOR,
    "xtick.major.width": SPINE_LINEWIDTH,
    "ytick.major.width": SPINE_LINEWIDTH,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "grid.color": GRID_COLOR,
    "grid.linewidth": GRID_LINEWIDTH,
    "grid.alpha": AXES_FRAME_ALPHA,
    "grid.linestyle": "-",
    "legend.fontsize": LEGEND_FONTSIZE,
    "legend.framealpha": 1.0,
    "legend.fancybox": True,
    "legend.edgecolor": LEGEND_FRAME_COLOR,
    "legend.facecolor": "white",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Roboto",
    "mathtext.it": "Roboto:style=italic",
    "mathtext.bf": "Roboto:weight=bold",
    "mathtext.bfit": "Roboto:style=italic:weight=bold",
    "mathtext.cal": "Roboto:style=italic",
    "mathtext.sf": "Roboto",
    "mathtext.tt": "Roboto",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply_paper_style() -> None:
    """Apply the final-size paper typography before creating a figure."""
    matplotlib.rcParams.update(PAPER_RC)


def pareto_method_label_path_effects() -> list[patheffects.AbstractPathEffect]:
    """Return the white text-outline treatment shared by Pareto labels."""
    return [
        patheffects.Stroke(
            linewidth=PARETO_METHOD_LABEL_HALO_LINEWIDTH,
            foreground=PARETO_METHOD_LABEL_HALO_COLOR,
        ),
        patheffects.Normal(),
    ]


def paper_legend_style(**overrides: object) -> dict[str, object]:
    """Return the shared Figure 1 legend design with optional local overrides."""
    return {**PAPER_LEGEND_STYLE, **overrides}


def finish_paper_legend(
    legend: Legend,
    *,
    frame_linewidth: float = LEGEND_FRAME_LINEWIDTH,
) -> Legend:
    """Apply the shared thin legend-frame finish and return the legend."""
    frame = legend.get_frame()
    frame.set_alpha(None)
    frame.set_facecolor(to_rgba("white", 1.0))
    frame.set_edgecolor(to_rgba(LEGEND_FRAME_COLOR, LEGEND_FRAME_ALPHA))
    frame.set_linewidth(frame_linewidth)
    frame.set_boxstyle(
        "round",
        pad=0.0,
        rounding_size=LEGEND_CORNER_ROUNDING,
    )
    return legend


def finish_paper_axes(axis: Axes) -> Axes:
    """Show every spine using the shared low-contrast paper frame."""
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(AXES_FRAME_COLOR)
        spine.set_alpha(AXES_FRAME_ALPHA)
        spine.set_linewidth(SPINE_LINEWIDTH)
    return axis


_IMPUTED_METHOD_NAMES: ContextVar[frozenset[str]] = ContextVar(
    "report_imputed_methods", default=frozenset(),
)


@contextmanager
def imputed_methods(names):
    """Mark imputed labels within one figure cohort, then restore its caller."""
    token = _IMPUTED_METHOD_NAMES.set(frozenset(names))
    try:
        yield
    finally:
        _IMPUTED_METHOD_NAMES.reset(token)


def figure_paths(
    output_stem: str,
    *,
    output_dir: Path | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> tuple[Path, ...]:
    """Resolve selected figure formats and their output directories."""
    formats = tuple(dict.fromkeys(formats))
    if not formats or any(format_name not in {"png", "pdf"} for format_name in formats):
        raise ValueError("Figure formats must contain png, pdf, or both")
    return tuple(
        (Path(output_dir) if output_dir is not None else Path("artifacts") / format_name)
        / f"{output_stem}.{format_name}"
        for format_name in formats
    )


def save_paper_figure(
    figure: Figure,
    *output_paths: Path | None,
    tight: bool = True,
    tight_height: bool = False,
    tight_height_padding: float = 0.045,
    tight_padding: float = 0.025,
) -> None:
    """Save only the selected raster or editable vector outputs."""
    paths = tuple(Path(path) for path in output_paths if path is not None)
    if not paths:
        raise ValueError("At least one figure output path is required")
    from matplotlib.text import Text
    imputed_names = _IMPUTED_METHOD_NAMES.get()
    marked = False
    for axis in figure.axes:
        for dimension in (axis.xaxis, axis.yaxis):
            labels = dimension.get_ticklabels()
            if any(label.get_text() in imputed_names for label in labels):
                dimension.set_ticks(dimension.get_ticklocs(),
                    labels=[label.get_text() + ("*" if label.get_text() in imputed_names else "") for label in labels])
                marked = True
    for text in figure.findobj(Text):
        if text.get_text() in imputed_names:
            text.set_text(text.get_text() + "*")
            marked = True
    if marked:
        figure.text(0.5, -0.12 / figure.get_figheight(), "* Includes imputed runs",
                    ha="center", va="bottom", fontsize=6.5, color=TICK_COLOR)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    if tight_height:
        figure.canvas.draw()
        tight_bbox = figure.get_tightbbox(figure.canvas.get_renderer())
        figure_width, figure_height = figure.get_size_inches()
        padding = tight_height_padding
        bbox_inches = Bbox.from_extents(
            0.0,
            min(-0.14, tight_bbox.y0 - padding) if marked else max(0.0, tight_bbox.y0 - padding),
            figure_width,
            min(figure_height, tight_bbox.y1 + padding),
        )
        pad_inches = 0.0
    else:
        bbox_inches = "tight" if tight else None
        if marked and not tight:
            bbox_inches = Bbox.from_extents(0, -0.14, figure.get_figwidth(), figure.get_figheight())
        pad_inches = tight_padding if tight else 0.1
    options = {
        "facecolor": "white",
        "bbox_inches": bbox_inches,
        "pad_inches": pad_inches,
    }
    for path in paths:
        figure.savefig(path, **({"dpi": MAIN_DPI} if path.suffix == ".png" else {}), **options)


ELO_CI_COLORS = {
    "default": "#28547C",
    "hp_tuned": "#28547C",
    "foundation": "#814719",
}


ELO_DEFAULT_BAR_EDGECOLOR = ELO_BAR_EDGE_COLORS["hp_tuned"]


ELO_DEFAULT_BAR_LINEWIDTH = 0.0


ELO_DEFAULT_BAR_WHITE_OUTLINE_WIDTH = 0.0


ELO_STYLE = {
    "figure_width": LOCKED_MAIN_FIGURE_WIDTH,
    "figure_height": 1.85,
    "method_label_fontsize": 9.5,
    "method_label_rotation": 35.0,
    "method_label_fontweight": "medium",
    "foundation_method_label_fontweight": "medium",
    "method_label_pad": 2.0,
    "tuned_bar_width": 0.726,
    "default_bar_width": 0.264,
    "category_edge_margin": 0.65,
    "preferred_y_limits": (700.0, 1500.0),
    "legend_fontsize": LEGEND_FONTSIZE,
    "legend_borderpad": LEGEND_BORDERPAD,
    "legend_left_inset": 0.45,
    "legend_top_inset": 0.45,
    "legend_handlelength": LEGEND_HANDLELENGTH,
    "legend_handletextpad": LEGEND_HANDLETEXTPAD,
    "legend_columnspacing": LEGEND_COLUMNSPACING,
    "legend_frame_linewidth": LEGEND_FRAME_LINEWIDTH,
    "imputed_label_fontsize": 7.5,
}


METRIC_RANK_ALL_LEFT = min(0.52, 0.90 / LOCKED_MAIN_FIGURE_WIDTH)


METRIC_RANK_RIGHT = 0.98


METRIC_RANK_WSPACE = 0.13


METRIC_RANK_PRIMARY_LEFT = 0.54


METRIC_RANK_ALL_AXES_WIDTH = (
    LOCKED_MAIN_FIGURE_WIDTH
    * (METRIC_RANK_RIGHT - METRIC_RANK_ALL_LEFT)
    / (4 + 3 * METRIC_RANK_WSPACE)
)


METRIC_RANK_HEIGHT_SCALE = 1.12


METRIC_RANK_ALL_AXES_HEIGHT = 3.15 * METRIC_RANK_HEIGHT_SCALE - 0.44 - 0.46


METRIC_RANK_STYLE = {
    "panel_width": LOCKED_MAIN_FIGURE_WIDTH / 4.0,
    "panel_height": 4.85 * METRIC_RANK_HEIGHT_SCALE,
    "primary_plot_width": METRIC_RANK_ALL_AXES_WIDTH
    / (METRIC_RANK_RIGHT - METRIC_RANK_PRIMARY_LEFT),
    "primary_plot_height": 2.85 * METRIC_RANK_HEIGHT_SCALE,
    "primary_top": 0.93,
    "primary_bottom": 0.93
    - METRIC_RANK_ALL_AXES_HEIGHT / (2.85 * METRIC_RANK_HEIGHT_SCALE),
    "primary_left": METRIC_RANK_PRIMARY_LEFT,
    "all_left": METRIC_RANK_ALL_LEFT,
    "right": METRIC_RANK_RIGHT,
    "wspace": METRIC_RANK_WSPACE,
    "all_axes_width": METRIC_RANK_ALL_AXES_WIDTH,
    "all_axes_height": METRIC_RANK_ALL_AXES_HEIGHT,
    "all_metric_height": 3.15 * METRIC_RANK_HEIGHT_SCALE,
    "multi_panel_width_scale": 4.0,
    "two_row_height_scale": 7.9 / 4.85,
    "header_space_inches": 0.44,
    "footer_space_inches": 0.46,
    "raw_point_size": 3.0,
    "iqr_linewidth": 1.0,
    "iqr_color": "#93999C",
}


SUBGROUP_RANK_COLORS = {
    **PERFORMANCE_COLORS,
    "better": "#2F6DA8",
    "leader": "#8C2232",
}


PARETO_AXES_BOX_ASPECT = 0.90


PARETO_DATA_MARGIN_FRACTION = 0.08


PARETO_OPTIMAL_CORNER_PADDING_POINTS = 0.0


PARETO_OPTIMAL_FONTSIZE = 7.5


PARETO_OPTIMAL_FONTWEIGHT = "medium"


PARETO_OPTIMAL_TEXT_COLOR = "#66521C"


PARETO_OPTIMAL_EDGE_COLOR = "#A58B3D"


PARETO_OPTIMAL_FACE_COLOR = "#F2E4AD"


PARETO_METHOD_LABEL_FONTWEIGHT = METHOD_LABEL_FONTWEIGHT


PARETO_METHOD_LABEL_HALO_COLOR = "#FFFFFF"


PARETO_METHOD_LABEL_HALO_LINEWIDTH = 1.25


PARETO_METHOD_LABEL_OPTICAL_Y_OFFSET = -0.7


PARETO_POINT_SIZES = {"o": 68.0, "oplus": 68.0, "D": 46.0}


PARETO_FRONTIER_POINT_SIZE_SCALE = 1.20


PARETO_NON_FRONTIER_POINT_SIZE_SCALE = 0.80


PARETO_FRONTIER_REGION_ZORDER = 0.5


PARETO_NON_FRONTIER_POINT_ZORDER = 2.0


PARETO_FRONTIER_LINE_ZORDER = 3.0


PARETO_FRONTIER_POINT_ZORDER = 4.0


PARETO_FRONTIER_LINEWIDTH = 1.1


PARETO_FRONTIER_RENDERED_DASH_PATTERN = (0.0, (6.0, 4.0))


PARETO_LEGEND_BORDERPAD = LEGEND_BORDERPAD


PARETO_LEGEND_FONTSIZE = LEGEND_FONTSIZE


PARETO_LEGEND_ANCHOR = (0.995, 0.995)


PARETO_LEGEND_MARKER_SIZES = {"o": 6.4, "oplus": 6.4, "D": 4.8}


PARETO_IMPUTED_LEGEND_SIZE = 52.0


PARETO_TUNED_PLUS_SIZE_SCALE = 0.42


PARETO_TUNED_PLUS_LINEWIDTH = 1.15


PARETO_IMPUTED_LEGEND_MARKER = "s"


PARETO_IMPUTED_OUTLINE_DASH_PATTERN = (0.0, (2.4, 1.2))


ELO_IMPUTED_LINEWIDTH = 1.1


ELO_IMPUTED_WHITE_HALO = 1.0


ELO_IMPUTED_RENDERED_DASH_PATTERN = (3.2, 1.6)


ELO_IMPUTED_LINESTYLE = (
    0.0,
    tuple(
        length / ELO_IMPUTED_LINEWIDTH
        for length in ELO_IMPUTED_RENDERED_DASH_PATTERN
    ),
)


PARETO_IMPUTED_OUTLINE_CLEARANCE = 1.65


PARETO_IMPUTED_OUTLINE_LINEWIDTH = 0.7


PARETO_POINT_ALPHA = 1.0


PARETO_POINT_EDGE_COLOR = "#FFFFFF"


PARETO_POINT_WHITE_OUTLINE_WIDTH = 1.1


PARETO_EXPORT_PADDING_INCHES = 0.04


PARETO_SIDE_LEGEND_WIDTH_SCALE = 0.9


PARETO_SIDE_LEGEND_GAP_PT = 4.0


PARETO_STYLE = {
    "compress_empty_interval": False,
    "highlight_frontier_and_foundation": False,
    "figure_width": 3.5,
    "figure_height": 3.40,
    "method_label_fontsize": METHOD_LABEL_FONTSIZE,
}


WINRATE_STYLE = {
    "figure_width": LOCKED_MAIN_FIGURE_WIDTH,
    "figure_height": 5.9,
    "cell_label_fontsize": CELL_LABEL_FONTSIZE,
    "x_method_fontsize": 8.5,
    "y_method_fontsize": 8.5,
    "x_rotation": 50.0,
}
