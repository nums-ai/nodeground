"""Randomness helpers used by benchmark pipelines."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import numpy as np
import torch

from nodeground.protocol import format_ratio_tag

_INDEX_NAMESPACE = "graph-ground-v1"
_SEED_MODULUS = 2**31 - 1


def _stable_seed_from_parts(*parts: object) -> int:
    payload = "||".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % _SEED_MODULUS


@dataclass(frozen=True)
class ExperimentIndex:
    """Single reproducibility primitive for one benchmark run."""

    index: int

    def __post_init__(self) -> None:
        if int(self.index) < 0:
            raise ValueError("index must be >= 0")

    def seed(self, domain: str, *parts: object) -> int:
        return _stable_seed_from_parts(_INDEX_NAMESPACE, int(self.index), str(domain), *parts)

    def global_seed(self, *, dataset_name: str) -> int:
        return self.seed("global", dataset_name)

    def split_seed(
        self,
        *,
        dataset_name: str,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
    ) -> int:
        return self.seed(
            "split",
            dataset_name,
            format_ratio_tag(train_ratio, val_ratio, test_ratio),
        )

    def train_seed(self, *, dataset_name: str, resolved_split_index: int) -> int:
        return self.seed("train", dataset_name, int(resolved_split_index))

    def hp_search_seed(self, *, dataset_name: str, resolved_split_index: int) -> int:
        return self.seed("hp_search", dataset_name, int(resolved_split_index))

    def hp_trial_seed(
        self,
        *,
        dataset_name: str,
        resolved_split_index: int,
        trial_index: int,
    ) -> int:
        return self.seed("hp_trial", dataset_name, int(resolved_split_index), int(trial_index))



def requested_index(args) -> int:
    """Resolve an explicit experiment index or the generic split index."""
    if getattr(args, "index", None) is not None:
        return int(args.index)
    if getattr(args, "split_index", None) is not None:
        return int(args.split_index)
    return 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def derive_split_seed(base_seed: int, split_index: int) -> int:
    rng = random.Random(int(base_seed))
    seed = int(base_seed)
    for _ in range(int(split_index) + 1):
        seed = rng.randint(0, 2**31 - 1)
    return int(seed)


__all__ = [
    "ExperimentIndex",
    "derive_split_seed",
    "requested_index",
    "set_seed",
]
