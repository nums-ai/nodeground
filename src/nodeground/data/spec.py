"""Dataset spec helpers for node-classification runs."""

from __future__ import annotations

from dataclasses import dataclass

from nodeground.data.catalog import get_dataset_loader, get_node_cls_dataset_list

DATA_OPTION_KEYS = frozenset({"feature_adapter_mode", "feature_adapter_dim", "feature_adapter_seed"})


@dataclass(frozen=True)
class DatasetSpec:
    """Minimal dataset metadata passed through a benchmark run."""

    name: str
    family: str
    group: str | None = None


def build_dataset_spec_from_args(args) -> DatasetSpec:
    dataset_name = str(getattr(args, "dataset", "")).strip()
    if not dataset_name:
        raise ValueError("--dataset is required.")

    available = set(get_node_cls_dataset_list())
    if dataset_name not in available:
        preview = ", ".join(sorted(available)[:12])
        raise ValueError(f"Unknown dataset {dataset_name!r}. Example available datasets: {preview}")
    return DatasetSpec(
        name=dataset_name,
        family="graph",
        group=get_dataset_loader(dataset_name),
    )


__all__ = ["DatasetSpec", "build_dataset_spec_from_args"]
