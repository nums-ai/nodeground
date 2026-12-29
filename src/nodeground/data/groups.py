"""Dataset-group membership, labels, order and classification rules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

LabelStyle = Literal["display", "storage", "artifact", "compact", "tex"]


@dataclass(frozen=True)
class DatasetGroupSpec:
    """One explicit dataset group shared by paper and appendix reports."""

    key: str
    label: str
    datasets: tuple[str, ...]
    storage_label: str | None = None
    artifact_label: str | None = None
    compact_label: str | None = None
    tex_label: str | None = None
    rule: str | None = None


@dataclass(frozen=True)
class DatasetValueGroupSpec:
    """One rule-derived group for a numeric or stored dataset property."""

    key: str
    label: str
    rule: str
    storage_label: str | None = None
    artifact_label: str | None = None
    compact_label: str | None = None
    tex_label: str | None = None
    expected_count: int | None = None


def _label(
    group: DatasetGroupSpec | DatasetValueGroupSpec,
    style: LabelStyle,
) -> str:
    if style == "display":
        return group.label
    if style == "storage":
        return group.storage_label or group.label
    if style == "artifact":
        return group.artifact_label or group.label
    if style == "compact":
        return group.compact_label or group.label
    if style == "tex":
        return group.tex_label or group.artifact_label or group.label
    raise ValueError(f"Unknown dataset-group label style: {style!r}")


def _datasets(*groups: DatasetGroupSpec) -> tuple[str, ...]:
    return tuple(sorted({dataset for group in groups for dataset in group.datasets}))


# Edit these atomic groups to change source membership. The storage label is the
# value written to the frozen statistics cache; the display label is used in plots.
SOURCE_FAMILY_GROUPS = (
    DatasetGroupSpec(
        key="pyg",
        label="PyG",
        datasets=(
            "amazon_computer",
            "amazon_photo",
            "blogcatalog",
            "citation_citeseer",
            "citeseer",
            "coauthor_cs",
            "coauthor_physics",
            "cora",
            "cora_ml",
            "dblp",
            "elliptic_bitcoin",
            "flickr",
            "full_cora",
            "pubmed",
            "wiki",
            "wiki_cs",
        ),
    ),
    DatasetGroupSpec(
        key="heterophilous",
        label="Heterophily",
        storage_label="Heteroph.",
        datasets=(
            "actor",
            "amazon_ratings",
            "chameleon",
            "cornell",
            "squirrel",
            "texas",
            "wisconsin",
        ),
    ),
    DatasetGroupSpec(
        key="graphland",
        label="GraphLand",
        storage_label="G-Land",
        datasets=("artnet-exp", "city-reviews", "tolokers-2"),
    ),
    DatasetGroupSpec(
        key="facebook100",
        label="Facebook100",
        storage_label="LINKX",
        datasets=(
            "amherst41",
            "cornell5",
            "genius",
            "johnshopkins55",
            "penn94",
            "reed98",
        ),
    ),
    DatasetGroupSpec(
        key="musae",
        label="MUSAE",
        datasets=("deezer", "facebook_large", "lastfm_asia"),
    ),
    DatasetGroupSpec(
        key="attributed",
        label="Attributed",
        storage_label="TAG",
        datasets=(
            "tag_bookchild",
            "tag_bookhis",
            "tag_citeseer",
            "tag_cora",
            "tag_cornell",
            "tag_pubmed",
            "tag_sportsfit",
            "tag_texas",
            "tag_washington",
            "tag_wikics",
            "tag_wisconsin",
        ),
    ),
    DatasetGroupSpec(
        key="city",
        label="City",
        storage_label="CityNet",
        datasets=("la", "london", "paris", "shanghai"),
    ),
    DatasetGroupSpec(
        key="ogb",
        label="OGB",
        datasets=("ogbn_arxiv",),
    ),
)

_SOURCE_BY_KEY = {group.key: group for group in SOURCE_FAMILY_GROUPS}

# Exhaustive groupwise analyses use four discovery channels. Their
# membership is derived from the atomic source groups above rather than copied.
DISCOVERY_ROUTE_GROUPS = (
    DatasetGroupSpec(
        key="pyg",
        label="PyG",
        datasets=_datasets(
            _SOURCE_BY_KEY["pyg"],
            _SOURCE_BY_KEY["graphland"],
            _SOURCE_BY_KEY["facebook100"],
            _SOURCE_BY_KEY["musae"],
            _SOURCE_BY_KEY["city"],
        ),
        rule="Discovered through a PyG-accessed loader or registered local fallback.",
    ),
    DatasetGroupSpec(
        key="hf_tag",
        label="HF TAG",
        datasets=_SOURCE_BY_KEY["attributed"].datasets,
        rule="Discovered through Graph-COM/Text-Attributed-Graphs on Hugging Face.",
    ),
    DatasetGroupSpec(
        key="heterophilous",
        label="Heterophilous",
        compact_label="Heteroph.",
        datasets=_SOURCE_BY_KEY["heterophilous"].datasets,
        rule="Discovered through the Heterophilous Graphs collection.",
    ),
    DatasetGroupSpec(
        key="ogb",
        label="OGB",
        datasets=_SOURCE_BY_KEY["ogb"].datasets,
        rule="Discovered through Open Graph Benchmark.",
    ),
)

COVERAGE_DOMAIN_GROUPS = (
    DatasetGroupSpec(
        key="social",
        label="Social",
        storage_label="Social/crowdsourcing",
        artifact_label="Social/crowdsourcing",
        datasets=(
            "amherst41",
            "artnet-exp",
            "blogcatalog",
            "cornell5",
            "deezer",
            "facebook_large",
            "flickr",
            "genius",
            "johnshopkins55",
            "lastfm_asia",
            "penn94",
            "reed98",
            "tolokers-2",
        ),
    ),
    DatasetGroupSpec(
        key="scholarly",
        label="Scholarly",
        storage_label="Scholarly/citation",
        artifact_label="Scholarly/citation",
        datasets=(
            "citation_citeseer",
            "citeseer",
            "coauthor_cs",
            "coauthor_physics",
            "cora",
            "cora_ml",
            "dblp",
            "full_cora",
            "ogbn_arxiv",
            "pubmed",
            "tag_citeseer",
            "tag_cora",
            "tag_pubmed",
        ),
    ),
    DatasetGroupSpec(
        key="web",
        label="Web",
        datasets=(
            "actor",
            "chameleon",
            "cornell",
            "squirrel",
            "tag_cornell",
            "tag_texas",
            "tag_washington",
            "tag_wikics",
            "tag_wisconsin",
            "texas",
            "wiki",
            "wiki_cs",
            "wisconsin",
        ),
    ),
    DatasetGroupSpec(
        key="commerce",
        label="Commerce",
        storage_label="Commerce/reviews",
        artifact_label="Commerce/reviews",
        datasets=(
            "amazon_computer",
            "amazon_photo",
            "amazon_ratings",
            "city-reviews",
            "tag_bookchild",
            "tag_bookhis",
            "tag_sportsfit",
        ),
    ),
    DatasetGroupSpec(
        key="transportation",
        label="Transport",
        storage_label="Transportation",
        artifact_label="Transportation",
        datasets=("la", "london", "paris", "shanghai"),
    ),
    DatasetGroupSpec(
        key="finance",
        label="Finance",
        datasets=("elliptic_bitcoin",),
    ),
)

_DOMAIN_BY_KEY = {group.key: group for group in COVERAGE_DOMAIN_GROUPS}


# The frozen statistics schema names the unified Web domain `Web/knowledge`.
# Retain that storage label while deriving membership from the canonical groups.
APPLICATION_DOMAIN_GROUPS = (
    _DOMAIN_BY_KEY["scholarly"],
    _DOMAIN_BY_KEY["social"],
    DatasetGroupSpec(
        key="web_knowledge",
        label="Web",
        storage_label="Web/knowledge",
        artifact_label="Web/knowledge",
        datasets=_DOMAIN_BY_KEY["web"].datasets,
    ),
    _DOMAIN_BY_KEY["commerce"],
    _DOMAIN_BY_KEY["transportation"],
    _DOMAIN_BY_KEY["finance"],
)

NODE_SCALE_GROUPS = (
    DatasetValueGroupSpec(
        "tiny",
        "Tiny",
        r"$N\leq2{,}000$",
        expected_count=9,
    ),
    DatasetValueGroupSpec(
        "small",
        "Small",
        r"$2{,}000<N\leq10{,}000$",
        expected_count=14,
    ),
    DatasetValueGroupSpec(
        "medium",
        "Medium",
        r"$10{,}000<N\leq100{,}000$",
        expected_count=19,
    ),
    DatasetValueGroupSpec(
        "large",
        "Large",
        r"$N>100{,}000$",
        expected_count=9,
    ),
)

HOMOPHILY_GROUPS = (
    DatasetValueGroupSpec("lt_0", "<0", r"$h_{\mathrm{adj}}<0$", tex_label=r"$<0$"),
    DatasetValueGroupSpec(
        "0_05", "0–0.5", r"$0\leq h_{\mathrm{adj}}<0.5$", artifact_label="0--0.5"
    ),
    DatasetValueGroupSpec(
        "gte_05",
        "≥0.5",
        r"$h_{\mathrm{adj}}\geq0.5$",
        artifact_label=">=0.5",
        tex_label=r"$\geq0.5$",
    ),
)

AVERAGE_DEGREE_THRESHOLDS = (5.0, 20.0)
AVERAGE_DEGREE_GROUPS = (
    DatasetValueGroupSpec(
        "low",
        "Low",
        r"average degree $\bar d\leq5$",
        expected_count=20,
    ),
    DatasetValueGroupSpec(
        "medium",
        "Medium",
        r"$5<\bar d\leq20$",
        expected_count=18,
    ),
    DatasetValueGroupSpec(
        "high",
        "High",
        r"average degree $\bar d>20$",
        expected_count=13,
    ),
)

FEATURE_NONZERO_THRESHOLDS = (0.01, 0.50)
FEATURE_SPARSITY_GROUPS = (
    DatasetValueGroupSpec(
        "sparse",
        "Sparse",
        r"feature nonzero fraction $\leq0.01$",
        expected_count=16,
    ),
    DatasetValueGroupSpec(
        "intermediate",
        "Intermediate",
        r"$0.01<$ feature nonzero fraction $\leq0.50$",
        expected_count=17,
    ),
    DatasetValueGroupSpec(
        "dense",
        "Dense",
        r"feature nonzero fraction $>0.50$",
        expected_count=18,
    ),
)

FEATURE_LABEL_AUC_THRESHOLD = 0.55
FEATURE_ALIGNMENT_GROUPS = (
    DatasetValueGroupSpec(
        "low",
        "Low",
        rf"feature-label AUROC $\leq{FEATURE_LABEL_AUC_THRESHOLD}$",
        expected_count=21,
    ),
    DatasetValueGroupSpec(
        "high",
        "High",
        rf"feature-label AUROC $>{FEATURE_LABEL_AUC_THRESHOLD}$",
        expected_count=30,
    ),
)

CLASS_IMBALANCE_THRESHOLDS = (2.0, 10.0)
CLASS_IMBALANCE_GROUPS = (
    DatasetValueGroupSpec(
        "low",
        "Low",
        r"largest-to-smallest class ratio $\leq2$",
        expected_count=15,
    ),
    DatasetValueGroupSpec(
        "medium",
        "Medium",
        r"$2<$ largest-to-smallest class ratio $\leq10$",
        expected_count=23,
    ),
    DatasetValueGroupSpec(
        "high",
        "High",
        r"largest-to-smallest class ratio $>10$",
        expected_count=13,
    ),
)

FEATURE_REPRESENTATION_GROUPS = (
    DatasetValueGroupSpec(
        "binary_like",
        "Binary-like",
        r"sampled binary fraction $>0.999$",
        storage_label="Binary-like",
        expected_count=24,
    ),
    DatasetValueGroupSpec(
        "dense",
        "Dense",
        r"nonzero fraction $>0.99$ and binary fraction $<0.01$",
        storage_label="Dense cont.",
        expected_count=16,
    ),
    DatasetValueGroupSpec(
        "mixed_sparse",
        "Mixed/sparse",
        "all other eligible feature matrices",
        storage_label="Mixed/sparse",
        expected_count=11,
    ),
)

FEATURE_COUNT_THRESHOLDS = (500, 5_000)
FEATURE_GROUPS = (
    DatasetValueGroupSpec(
        "low",
        "Low",
        r"native feature count $F\leq500$",
        expected_count=15,
    ),
    DatasetValueGroupSpec(
        "medium",
        "Medium",
        r"native feature count $500<F<5000$",
        expected_count=31,
    ),
    DatasetValueGroupSpec(
        "high",
        "High",
        r"native feature count $F\geq5000$",
        expected_count=5,
    ),
)

TARGET_GROUPS = (
    DatasetValueGroupSpec(
        "binary", "Binary", r"$C=2$", storage_label="Binary", expected_count=11
    ),
    DatasetValueGroupSpec(
        "3_10",
        "3–10",
        r"$3\leq C\leq10$",
        storage_label="3--10 classes",
        artifact_label="3--10",
        expected_count=32,
    ),
    DatasetValueGroupSpec(
        "gt_10",
        ">10",
        r"$C>10$",
        storage_label=">10 classes",
        tex_label=r"$>10$",
        expected_count=8,
    ),
)

TARGET_TASK_GROUPS = (
    DatasetValueGroupSpec(
        "binary", "Binary", r"$C=2$", storage_label="Binary", expected_count=11
    ),
    DatasetValueGroupSpec(
        "multiclass",
        "Multiclass",
        r"$C>2$",
        storage_label="Multiclass",
        expected_count=40,
    ),
)

DATASET_GROUPS = {
    "source_family": SOURCE_FAMILY_GROUPS,
    "discovery_route": DISCOVERY_ROUTE_GROUPS,
    "application_domain": APPLICATION_DOMAIN_GROUPS,
    "coverage_domain": COVERAGE_DOMAIN_GROUPS,
}
DATASET_VALUE_GROUPS = {
    "node_scale": NODE_SCALE_GROUPS,
    "average_degree": AVERAGE_DEGREE_GROUPS,
    "homophily": HOMOPHILY_GROUPS,
    "features": FEATURE_GROUPS,
    "feature_sparsity": FEATURE_SPARSITY_GROUPS,
    "feature_alignment": FEATURE_ALIGNMENT_GROUPS,
    "class_imbalance": CLASS_IMBALANCE_GROUPS,
    "targets": TARGET_GROUPS,
}
_DIMENSION_LABELS = {
    "source_family": "Source",
    "discovery_route": "Source",
    "application_domain": "Domain",
    "coverage_domain": "Domain",
    "node_scale": "Node scale",
    "average_degree": "Average degree",
    "homophily": "Homophily",
    "features": "Features",
    "feature_sparsity": "Feature sparsity",
    "feature_alignment": "Feature-label alignment",
    "class_imbalance": "Class imbalance",
    "targets": "Targets",
}


def _validate_explicit_groups() -> tuple[str, ...]:
    canonical: set[str] | None = None
    for taxonomy, groups in DATASET_GROUPS.items():
        keys = [group.key for group in groups]
        if len(keys) != len(set(keys)):
            raise RuntimeError(f"Duplicate group keys in {taxonomy}")
        members = [dataset for group in groups for dataset in group.datasets]
        if len(members) != len(set(members)):
            raise RuntimeError(f"Duplicate dataset assignment in {taxonomy}")
        dataset_set = set(members)
        if canonical is None:
            canonical = dataset_set
        elif dataset_set != canonical:
            raise RuntimeError(
                f"Dataset taxonomy {taxonomy} does not cover the canonical cohort"
            )
    return tuple(sorted(canonical or ()))


DATASETS = _validate_explicit_groups()


def dataset_group_specs(taxonomy: str) -> tuple[DatasetGroupSpec, ...]:
    """Return explicit groups for one taxonomy in canonical display order."""
    try:
        return DATASET_GROUPS[taxonomy]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset taxonomy: {taxonomy!r}") from exc


def dataset_group_mapping(
    taxonomy: str,
    *,
    label_style: LabelStyle = "display",
    datasets: tuple[str, ...] | list[str] | None = None,
) -> dict[str, str]:
    """Map datasets to group labels for one explicit taxonomy."""
    mapping = {
        dataset: _label(group, label_style)
        for group in dataset_group_specs(taxonomy)
        for dataset in group.datasets
    }
    if datasets is None:
        return mapping
    requested = set(datasets)
    missing = sorted(requested - set(mapping))
    if missing:
        raise ValueError(f"Missing {taxonomy} assignments: {missing}")
    return {dataset: mapping[dataset] for dataset in datasets}


def dataset_group_counts(
    taxonomy: str, *, label_style: LabelStyle = "display"
) -> dict[str, int]:
    """Return full-cohort group sizes in canonical order."""
    return {
        _label(group, label_style): len(group.datasets)
        for group in dataset_group_specs(taxonomy)
    }


def dataset_group_label_map(
    taxonomy: str,
    *,
    from_style: LabelStyle,
    to_style: LabelStyle,
) -> dict[str, str]:
    """Translate explicit group labels between storage and presentation forms."""
    return {
        _label(group, from_style): _label(group, to_style)
        for group in dataset_group_specs(taxonomy)
    }


def value_group_specs(dimension: str) -> tuple[DatasetValueGroupSpec, ...]:
    try:
        return DATASET_VALUE_GROUPS[dimension]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset value dimension: {dimension!r}") from exc


def value_group_label_map(
    dimension: str,
    *,
    from_style: LabelStyle,
    to_style: LabelStyle,
) -> dict[str, str]:
    """Translate rule-derived group labels between stored and rendered forms."""
    return {
        _label(group, from_style): _label(group, to_style)
        for group in value_group_specs(dimension)
    }


def _value_group_label(
    dimension: str,
    key: str,
    label_style: LabelStyle,
) -> str:
    for group in value_group_specs(dimension):
        if group.key == key:
            return _label(group, label_style)
    raise ValueError(f"Unknown {dimension} group: {key!r}")


def node_scale_group(
    num_nodes: int | str, *, label_style: LabelStyle = "display"
) -> str:
    value = int(num_nodes)
    key = (
        "tiny"
        if value <= 2_000
        else "small"
        if value <= 10_000
        else "medium"
        if value <= 100_000
        else "large"
    )
    return _value_group_label("node_scale", key, label_style)


def homophily_group(
    adjusted_homophily: float | str, *, label_style: LabelStyle = "display"
) -> str:
    value = float(adjusted_homophily)
    key = "lt_0" if value < 0.0 else "0_05" if value < 0.5 else "gte_05"
    return _value_group_label("homophily", key, label_style)


def average_degree_group(
    average_degree: float | str, *, label_style: LabelStyle = "display"
) -> str:
    value = float(average_degree)
    low_max, medium_max = AVERAGE_DEGREE_THRESHOLDS
    key = "low" if value <= low_max else "medium" if value <= medium_max else "high"
    return _value_group_label("average_degree", key, label_style)


def feature_sparsity_group(
    nonzero_fraction: float | str, *, label_style: LabelStyle = "display"
) -> str:
    value = float(nonzero_fraction)
    sparse_max, intermediate_max = FEATURE_NONZERO_THRESHOLDS
    key = (
        "sparse"
        if value <= sparse_max
        else "intermediate"
        if value <= intermediate_max
        else "dense"
    )
    return _value_group_label("feature_sparsity", key, label_style)


def feature_alignment_group(
    feature_label_auc: float | str, *, label_style: LabelStyle = "display"
) -> str:
    key = "low" if float(feature_label_auc) <= FEATURE_LABEL_AUC_THRESHOLD else "high"
    return _value_group_label("feature_alignment", key, label_style)


def class_imbalance_group(
    imbalance_ratio: float | str, *, label_style: LabelStyle = "display"
) -> str:
    value = float(imbalance_ratio)
    low_max, medium_max = CLASS_IMBALANCE_THRESHOLDS
    key = "low" if value <= low_max else "medium" if value <= medium_max else "high"
    return _value_group_label("class_imbalance", key, label_style)


def _stored_value_group(
    dimension: str,
    stored_label: str,
    label_style: LabelStyle,
) -> str:
    for group in value_group_specs(dimension):
        if _label(group, "storage") == stored_label:
            return _label(group, label_style)
    raise ValueError(f"Unknown stored {dimension} group: {stored_label!r}")


def feature_group(
    num_features: int | str, *, label_style: LabelStyle = "display"
) -> str:
    """Apply the shared 500 boundary and NodeGround's 5,000-feature tail split."""
    value = int(num_features)
    low_max, high_min = FEATURE_COUNT_THRESHOLDS
    key = "low" if value <= low_max else "medium" if value < high_min else "high"
    return _value_group_label("features", key, label_style)


def target_group(stored_label: str, *, label_style: LabelStyle = "display") -> str:
    return _stored_value_group("targets", stored_label, label_style)


def target_task_group(stored_label: str, *, label_style: LabelStyle = "display") -> str:
    """Collapse the frozen target-cardinality bins into binary/multiclass."""
    detailed_group = target_group(stored_label)
    key = "binary" if detailed_group == "Binary" else "multiclass"
    for group in TARGET_TASK_GROUPS:
        if group.key == key:
            return _label(group, label_style)
    raise RuntimeError(f"Unknown target-task group: {key!r}")


def target_task_group_labels(*, label_style: LabelStyle = "display") -> tuple[str, ...]:
    return tuple(_label(group, label_style) for group in TARGET_TASK_GROUPS)


def classify_feature_representation(
    *, nonzero_fraction: float, binary_fraction: float
) -> str:
    """Return the storage label for the frozen feature-group rule."""
    key = (
        "binary_like"
        if binary_fraction > 0.999
        else "dense"
        if nonzero_fraction > 0.99 and binary_fraction < 0.01
        else "mixed_sparse"
    )
    for group in FEATURE_REPRESENTATION_GROUPS:
        if group.key == key:
            return _label(group, "storage")
    raise RuntimeError(f"Unknown feature-representation group: {key!r}")


def classify_target_cardinality(num_classes: int) -> str:
    """Return the storage label for the frozen target-group rule."""
    key = "binary" if num_classes == 2 else "3_10" if num_classes <= 10 else "gt_10"
    return _value_group_label("targets", key, "storage")


def dataset_group_dimensions(
    view: Literal["detailed", "coverage"] = "detailed",
    *,
    label_style: LabelStyle = "display",
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return ordered group labels for heatmaps or appendix groupwise analyses."""
    if view == "detailed":
        explicit = ("application_domain", "source_family")
    elif view == "coverage":
        explicit = ("discovery_route", "coverage_domain")
    else:
        raise ValueError(f"Unknown dataset-group view: {view!r}")
    dimensions = [
        (
            _DIMENSION_LABELS[taxonomy],
            tuple(
                _label(group, label_style) for group in dataset_group_specs(taxonomy)
            ),
        )
        for taxonomy in explicit
    ]
    dimensions.extend(
        (
            _DIMENSION_LABELS[dimension],
            tuple(_label(group, label_style) for group in value_group_specs(dimension)),
        )
        for dimension in ("node_scale", "homophily", "features", "targets")
    )
    return tuple(dimensions)


def dataset_group_rules(
    *, label_style: LabelStyle = "artifact"
) -> dict[str, dict[str, str]]:
    """Return coverage-view assignment rules keyed by their rendered labels."""
    rules: dict[str, dict[str, str]] = {}
    for taxonomy in ("discovery_route", "coverage_domain"):
        dimension = _DIMENSION_LABELS[taxonomy]
        rules[dimension] = {}
        for group in dataset_group_specs(taxonomy):
            rule = group.rule
            if rule is None:
                rule = (
                    "Manual MECE assignment to the "
                    f"{_label(group, 'artifact')} application domain."
                )
            rules[dimension][_label(group, label_style)] = rule
    for dimension in ("node_scale", "homophily", "features", "targets"):
        rules[_DIMENSION_LABELS[dimension]] = {
            _label(group, label_style): group.rule
            for group in value_group_specs(dimension)
        }
    return rules


def dataset_dimension_label_maps(
    view: Literal["detailed", "coverage"] = "detailed",
    *,
    from_style: LabelStyle,
    to_style: LabelStyle,
) -> dict[str, dict[str, str]]:
    """Translate all group labels for one ordered dataset-group view."""
    if view == "detailed":
        explicit = ("application_domain", "source_family")
    elif view == "coverage":
        explicit = ("discovery_route", "coverage_domain")
    else:
        raise ValueError(f"Unknown dataset-group view: {view!r}")
    maps = {
        _DIMENSION_LABELS[taxonomy]: dataset_group_label_map(
            taxonomy, from_style=from_style, to_style=to_style
        )
        for taxonomy in explicit
    }
    maps.update(
        {
            _DIMENSION_LABELS[dimension]: value_group_label_map(
                dimension, from_style=from_style, to_style=to_style
            )
            for dimension in ("node_scale", "homophily", "features", "targets")
        }
    )
    return maps


def expected_detailed_composition() -> dict[str, dict[str, int]]:
    """Return expected storage-label counts for the frozen statistics cache."""
    return {
        "source_family": dataset_group_counts("source_family", label_style="storage"),
        "application_domain": dataset_group_counts(
            "application_domain", label_style="storage"
        ),
        "feature_representation": {
            _label(group, "storage"): int(group.expected_count)
            for group in FEATURE_REPRESENTATION_GROUPS
            if group.expected_count is not None
        },
        "target_cardinality": {
            _label(group, "storage"): int(group.expected_count)
            for group in TARGET_GROUPS
            if group.expected_count is not None
        },
    }


def assign_dataset_groups(
    rows: Iterable[Mapping[str, object]],
) -> dict[str, dict[str, str]]:
    """Classify dataset statistics using the shared subgroup rules."""
    return {
        row["dataset"]: {
            "node_scale": node_scale_group(row["num_nodes"]),
            "average_degree": average_degree_group(row["average_degree"]),
            "homophily": homophily_group(row["adjusted_homophily"]),
            "features": feature_group(row["num_features"]),
            "feature_sparsity": feature_sparsity_group(row["feature_nonzero_fraction"]),
            "feature_alignment": feature_alignment_group(row["feature_similarity_auc"]),
            "targets": target_group(row["target_cardinality"]),
            "class_imbalance": class_imbalance_group(row["class_imbalance_ratio"]),
        }
        for row in rows
    }


__all__ = [
    "APPLICATION_DOMAIN_GROUPS",
    "AVERAGE_DEGREE_GROUPS",
    "AVERAGE_DEGREE_THRESHOLDS",
    "CLASS_IMBALANCE_GROUPS",
    "CLASS_IMBALANCE_THRESHOLDS",
    "COVERAGE_DOMAIN_GROUPS",
    "DATASETS",
    "DATASET_GROUPS",
    "DATASET_VALUE_GROUPS",
    "DISCOVERY_ROUTE_GROUPS",
    "FEATURE_ALIGNMENT_GROUPS",
    "FEATURE_COUNT_THRESHOLDS",
    "FEATURE_GROUPS",
    "FEATURE_LABEL_AUC_THRESHOLD",
    "FEATURE_NONZERO_THRESHOLDS",
    "FEATURE_SPARSITY_GROUPS",
    "HOMOPHILY_GROUPS",
    "NODE_SCALE_GROUPS",
    "SOURCE_FAMILY_GROUPS",
    "TARGET_GROUPS",
    "TARGET_TASK_GROUPS",
    "DatasetGroupSpec",
    "DatasetValueGroupSpec",
    "assign_dataset_groups",
    "average_degree_group",
    "class_imbalance_group",
    "classify_feature_representation",
    "classify_target_cardinality",
    "dataset_dimension_label_maps",
    "dataset_group_counts",
    "dataset_group_dimensions",
    "dataset_group_label_map",
    "dataset_group_mapping",
    "dataset_group_rules",
    "dataset_group_specs",
    "expected_detailed_composition",
    "feature_alignment_group",
    "feature_group",
    "feature_sparsity_group",
    "homophily_group",
    "node_scale_group",
    "target_group",
    "target_task_group",
    "target_task_group_labels",
    "value_group_label_map",
    "value_group_specs",
]
