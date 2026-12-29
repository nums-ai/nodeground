"""Dataset-domain styling and subgroup figure layout."""

from __future__ import annotations

from nodeground.data.groups import (
    LabelStyle,
    dataset_group_label_map,
    dataset_group_specs,
    value_group_label_map,
)

from . import palette

DATASET_DOMAIN_MARKER = "o"
DOMAIN_STYLE_GROUP_KEYS = (
    "scholarly",
    "social",
    "web",
    "commerce",
    "transportation",
    "finance",
)
DOMAIN_COLORS = {
    "social": palette.ORANGE,
    "scholarly": palette.BLUE,
    "web": palette.TEAL,
    "commerce": palette.OCHRE,
    "transportation": palette.VIOLET,
    "finance": palette.ROSE,
}


def dataset_domain_styles(
    *, label_style: LabelStyle = "storage"
) -> dict[str, tuple[str, str]]:
    """Return the color and marker for each domain in figure order."""
    groups = {group.key: group for group in dataset_group_specs("coverage_domain")}
    labels = dataset_group_label_map(
        "coverage_domain", from_style="storage", to_style=label_style,
    )
    return {
        labels[groups[key].storage_label or groups[key].label]:
            (DOMAIN_COLORS[key], DATASET_DOMAIN_MARKER)
        for key in DOMAIN_STYLE_GROUP_KEYS
    }


FIGURE_6_SUBGROUP_SCHEMA = (
    ("Scale", (("node_scale", "# Nodes"),)),
    (
        "Topology",
        (
            ("average_degree", "Average\ndegree"),
            ("homophily", "Label\nhomophily"),
        ),
    ),
    (
        "Features",
        (
            ("features", "# Features"),
            ("feature_sparsity", "Nonzero\nfraction"),
            ("feature_alignment", "Label\nAUROC"),
        ),
    ),
    (
        "Targets",
        (
            ("targets", "# Classes"),
            ("class_imbalance", "Class\nimbalance"),
        ),
    ),
)



def figure_6_subgroup_dimensions(
    *, label_style: LabelStyle = "display"
) -> tuple[tuple[str, tuple[tuple[str, str, tuple[str, ...]], ...]], ...]:
    """Return the ordered Figure 6 section, dimension, and subgroup labels."""
    return tuple(
        (
            section,
            tuple(
                (
                    key,
                    label,
                    tuple(value_group_label_map(
                        key, from_style="storage", to_style=label_style,
                    ).values()),
                )
                for key, label in dimensions
            ),
        )
        for section, dimensions in FIGURE_6_SUBGROUP_SCHEMA
    )


__all__ = [
    "DATASET_DOMAIN_MARKER", "DOMAIN_COLORS", "DOMAIN_STYLE_GROUP_KEYS",
    "FIGURE_6_SUBGROUP_SCHEMA", "dataset_domain_styles", "figure_6_subgroup_dimensions",
]
