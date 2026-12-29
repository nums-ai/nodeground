"""Place Pareto labels around protected markers, legends and axis bounds."""
from __future__ import annotations

import math

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .style import PARETO_METHOD_LABEL_HALO_LINEWIDTH, PARETO_METHOD_LABEL_OPTICAL_Y_OFFSET


def _label_candidates() -> tuple[tuple[float, float, str], ...]:
    """Return nearby positions, prioritizing above, below, right, then left."""
    angles = (
        0.0,
        180.0,
        90.0,
        -90.0,
        22.5,
        -22.5,
        157.5,
        -157.5,
        45.0,
        -45.0,
        135.0,
        -135.0,
        67.5,
        -67.5,
        112.5,
        -112.5,
    )
    candidates = []
    for radius in range(7, 81, 2):
        for angle in angles:
            radians = math.radians(angle)
            x_offset = radius * math.sin(radians)
            y_offset = radius * math.cos(radians)
            vertical = (
                "bottom" if y_offset > 1.0 else "top" if y_offset < -1.0 else "center"
            )
            candidates.append((x_offset, y_offset, vertical))
    return tuple(candidates)


def _pad_display_box(box, padding: float):
    return matplotlib.transforms.Bbox.from_extents(
        box.x0 - padding,
        box.y0 - padding,
        box.x1 + padding,
        box.y1 + padding,
    )


def _artist_window_extent(artist, renderer):
    """Measure an artist, using its optional background patch when present."""
    bbox_patch = artist.get_bbox_patch() if hasattr(artist, "get_bbox_patch") else None
    return (
        bbox_patch.get_window_extent(renderer)
        if bbox_patch is not None
        else artist.get_window_extent(renderer)
    )


def place_pareto_labels(
    figure: plt.Figure,
    axis: plt.Axes,
    annotations: list[object],
    *,
    marker_points: list[tuple[float, float]],
    reserved_artists: tuple[object, ...],
    marker_radius_points: float,
    label_candidates: tuple[tuple[float, float, str], ...] | None = None,
    allow_horizontal_overflow: bool = False,
    allow_global_fallback: bool = False,
) -> None:
    """Place method labels tightly without colliding with other protected marks."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    points_to_pixels = figure.dpi / 72.0
    label_padding = (PARETO_METHOD_LABEL_HALO_LINEWIDTH / 2.0 + 0.5) * points_to_pixels
    reserved_padding = 1.5 * points_to_pixels
    marker_radius = (marker_radius_points + 1.0) * points_to_pixels
    axis_padding = 1.0 * points_to_pixels
    axis_box = axis.get_window_extent(renderer)
    safe_axis_box = matplotlib.transforms.Bbox.from_extents(
        axis_box.x0 + axis_padding,
        axis_box.y0 + axis_padding,
        axis_box.x1 - axis_padding,
        axis_box.y1 - axis_padding,
    )
    reserved_boxes = []
    for artist in reserved_artists:
        box = _artist_window_extent(artist, renderer)
        reserved_boxes.append(_pad_display_box(box, reserved_padding))
    marker_boxes = [
        (
            marker_x,
            marker_y,
            matplotlib.transforms.Bbox.from_extents(
                marker_x - marker_radius,
                marker_y - marker_radius,
                marker_x + marker_radius,
                marker_y + marker_radius,
            ),
        )
        for marker_x, marker_y in (
            axis.transData.transform(point) for point in marker_points
        )
    ]

    def other_marker_boxes(target_x: float, target_y: float) -> list[object]:
        """Exclude one associated marker while retaining coincident obstacles."""
        associated_marker_skipped = False
        boxes = []
        for marker_x, marker_y, box in marker_boxes:
            if (
                not associated_marker_skipped
                and math.isclose(marker_x, target_x, abs_tol=0.5)
                and math.isclose(marker_y, target_y, abs_tol=0.5)
            ):
                associated_marker_skipped = True
                continue
            boxes.append(box)
        return boxes

    candidates = label_candidates or _label_candidates()
    options_by_annotation = []
    obstacle_boxes_by_annotation = {}
    relative_boxes_by_annotation = {}
    for annotation in annotations:
        target_x, target_y = axis.transData.transform(annotation.xy)
        other_markers = other_marker_boxes(target_x, target_y)
        obstacle_boxes_by_annotation[id(annotation)] = other_markers
        relative_boxes = {}
        for horizontal in ("left", "center", "right"):
            for vertical in ("bottom", "center", "top"):
                annotation.set_position((0.0, 0.0))
                annotation.set_horizontalalignment(horizontal)
                annotation.set_verticalalignment(vertical)
                annotation.draw(renderer)
                box = _artist_window_extent(annotation, renderer)
                relative_boxes[horizontal, vertical] = (
                    box.x0 - target_x,
                    box.y0 - target_y,
                    box.x1 - target_x,
                    box.y1 - target_y,
                )
        relative_boxes_by_annotation[id(annotation)] = relative_boxes

        options = []
        rejected = {"axis": 0, "reserved": 0, "marker": 0}
        for x_offset, y_offset, vertical in candidates:
            if vertical == "center":
                y_offset += PARETO_METHOD_LABEL_OPTICAL_Y_OFFSET
            horizontal = (
                "left" if x_offset > 1.0 else "right" if x_offset < -1.0 else "center"
            )
            pixel_x = target_x + x_offset * points_to_pixels
            pixel_y = target_y + y_offset * points_to_pixels
            relative = relative_boxes[horizontal, vertical]
            box = matplotlib.transforms.Bbox.from_extents(
                pixel_x + relative[0],
                pixel_y + relative[1],
                pixel_x + relative[2],
                pixel_y + relative[3],
            )
            padded_box = _pad_display_box(box, label_padding)
            if (
                (
                    not allow_horizontal_overflow
                    and (
                        padded_box.x0 < safe_axis_box.x0
                        or padded_box.x1 > safe_axis_box.x1
                    )
                )
                or padded_box.y0 < safe_axis_box.y0
                or padded_box.y1 > safe_axis_box.y1
            ):
                rejected["axis"] += 1
                continue
            if any(padded_box.overlaps(box) for box in reserved_boxes):
                rejected["reserved"] += 1
                continue
            if any(padded_box.overlaps(box) for box in other_markers):
                rejected["marker"] += 1
                continue
            options.append((x_offset, y_offset, vertical, horizontal, padded_box))
        if not options and not allow_global_fallback:
            raise RuntimeError(
                f"No valid Pareto label position for {annotation.get_text()}: "
                f"{rejected}"
            )
        options_by_annotation.append((annotation, options))

    ordered = sorted(
        options_by_annotation,
        key=lambda item: (len(item[1]), -float(item[0].xy[1]), item[0].get_text()),
    )
    assignments: dict[int, tuple] = {}
    searched_options = 0

    def place_next(index: int, placed_boxes: list[object]) -> bool:
        nonlocal searched_options
        if index == len(ordered):
            return True
        annotation, options = ordered[index]
        for option in options:
            if allow_global_fallback:
                searched_options += 1
                if searched_options > 20_000:
                    return False
            candidate_box = option[-1]
            if any(candidate_box.overlaps(other) for other in placed_boxes):
                continue
            assignments[id(annotation)] = option
            if place_next(index + 1, [*placed_boxes, candidate_box]):
                return True
        assignments.pop(id(annotation), None)
        return False

    used_global_grid = False
    if not place_next(0, []):
        if not allow_global_fallback:
            labels = ", ".join(annotation.get_text() for annotation in annotations)
            raise RuntimeError(f"No collision-free Pareto label placement for: {labels}")
        # Dense local experiments can have coincident or nearly coincident points.
        # A global grid bounds placement work and retains every label and marker.
        assignments.clear()
        used_global_grid = True
        rectangles = [relative_boxes_by_annotation[id(a)]["center", "center"]
                      for a in annotations]
        width = max(r[2] - r[0] for r in rectangles) + 2 * label_padding + 8
        height = max(r[3] - r[1] for r in rectangles) + 2 * label_padding + 8
        grid = [(x, y)
                for x in np.arange(safe_axis_box.x0 + width / 2,
                                   safe_axis_box.x1 - width / 2 + 0.1, width)
                for y in np.arange(safe_axis_box.y0 + height / 2,
                                   safe_axis_box.y1 - height / 2 + 0.1, height)]
        placed_boxes = []
        for annotation, _ in ordered:
            target_x, target_y = axis.transData.transform(annotation.xy)
            relative = relative_boxes_by_annotation[id(annotation)]["center", "center"]
            obstacles = reserved_boxes + obstacle_boxes_by_annotation[id(annotation)]
            for x, y in sorted(grid, key=lambda p: (p[0] - target_x) ** 2
                              + (p[1] - target_y) ** 2):
                pixel_x = x - (relative[0] + relative[2]) / 2
                pixel_y = y - (relative[1] + relative[3]) / 2
                box = _pad_display_box(matplotlib.transforms.Bbox.from_extents(
                    pixel_x + relative[0], pixel_y + relative[1],
                    pixel_x + relative[2], pixel_y + relative[3],
                ), label_padding)
                if any(box.overlaps(other) for other in obstacles + placed_boxes):
                    continue
                assignments[id(annotation)] = (
                    (pixel_x - target_x) / points_to_pixels,
                    (pixel_y - target_y) / points_to_pixels, "center", "center", box,
                )
                placed_boxes.append(box)
                break
            else:
                raise RuntimeError("Pareto labels need a larger figure canvas")

    options_by_id = {
        id(annotation): options for annotation, options in options_by_annotation
    }
    for _pass in range(0 if used_global_grid else len(annotations)):
        changed = False
        for annotation in annotations:
            annotation_id = id(annotation)
            current = assignments[annotation_id]
            other_boxes = [
                assignment[-1]
                for other_id, assignment in assignments.items()
                if other_id != annotation_id
            ]
            for option in options_by_id[annotation_id]:
                if option is current:
                    break
                if any(option[-1].overlaps(other) for other in other_boxes):
                    continue
                assignments[annotation_id] = option
                changed = True
                break
        if not changed:
            break

    for annotation in annotations:
        x_offset, y_offset, vertical, horizontal, _box = assignments[id(annotation)]
        annotation.set_position((x_offset, y_offset))
        annotation.set_horizontalalignment(horizontal)
        annotation.set_verticalalignment(vertical)
        if used_global_grid:
            axis.annotate("", xy=annotation.xy, xytext=(x_offset, y_offset),
                          textcoords="offset points", zorder=1,
                          arrowprops={"arrowstyle": "-", "linewidth": 0.6,
                                      "color": annotation.get_color(), "alpha": 0.65,
                                      "shrinkA": 8, "shrinkB": 5})
    figure.canvas.draw()
    verified_boxes = []
    for annotation in annotations:
        box = _pad_display_box(
            _artist_window_extent(annotation, renderer), label_padding
        )
        if (
            (
                (
                    not allow_horizontal_overflow
                    and (box.x0 < safe_axis_box.x0 or box.x1 > safe_axis_box.x1)
                )
                or box.y0 < safe_axis_box.y0
                or box.y1 > safe_axis_box.y1
            )
            or any(box.overlaps(other) for other in reserved_boxes)
            or any(
                box.overlaps(other)
                for other in obstacle_boxes_by_annotation[id(annotation)]
            )
            or any(box.overlaps(other) for other in verified_boxes)
        ):
            raise RuntimeError(
                f"Invalid final Pareto label placement for {annotation.get_text()}"
            )
        verified_boxes.append(box)
