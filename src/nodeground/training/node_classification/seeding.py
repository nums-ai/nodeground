"""Seed-derivation helpers for node-classification training."""

from __future__ import annotations

from nodeground.runtime.seeding import derive_split_seed


def _derive_split_seed(args, dataset_name: str) -> int:
    experiment_index = getattr(args, "experiment_index", None)
    if experiment_index is not None:
        return int(
            experiment_index.split_seed(
                dataset_name=str(dataset_name),
                train_ratio=float(getattr(args, "train_ratio", 0.5)),
                val_ratio=float(getattr(args, "val_ratio", 0.25)),
                test_ratio=float(getattr(args, "test_ratio", 0.25)),
            )
        )
    return int(getattr(args, "seed", 42))


def _derive_train_seed(args, dataset_name: str, split_index: int) -> int:
    experiment_index = getattr(args, "experiment_index", None)
    if experiment_index is not None:
        return int(
            experiment_index.train_seed(
                dataset_name=str(dataset_name),
                resolved_split_index=int(split_index),
            )
        )
    return int(derive_split_seed(int(getattr(args, "seed", 42)), int(split_index)))


def _derive_hp_search_seed(args, dataset_name: str, split_index: int) -> int:
    experiment_index = getattr(args, "experiment_index", None)
    if experiment_index is not None:
        return int(
            experiment_index.hp_search_seed(
                dataset_name=str(dataset_name),
                resolved_split_index=int(split_index),
            )
        )
    return _derive_train_seed(args, dataset_name, split_index)


__all__ = [
    "_derive_hp_search_seed",
    "_derive_split_seed",
    "_derive_train_seed",
]
