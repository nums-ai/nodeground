"""NumPy-only multiclass ECOC construction and log-probability aggregation."""

from __future__ import annotations

import math
import numpy as np


def ecoc_row_count(
    n_classes: int,
    *,
    alphabet_size: int,
    redundancy: int = 4,
) -> int:
    n_classes = int(n_classes)
    alphabet_size = int(alphabet_size)
    redundancy = max(1, int(redundancy))
    if n_classes < 2:
        raise ValueError("ECOC requires at least two classes.")
    if alphabet_size < 2:
        raise ValueError("ECOC alphabet_size must be at least two.")
    if n_classes <= alphabet_size:
        return 1
    log_cover = math.ceil(math.log(max(n_classes, 2), alphabet_size))
    cover = math.ceil(n_classes / max(alphabet_size - 1, 1))
    base = max(log_cover, cover)
    candidate = base * redundancy
    cap = max(base, 4 * max(log_cover, 1))
    return max(base, min(candidate, cap))


def generate_ecoc_codebook(
    n_classes: int,
    *,
    seed: int,
    alphabet_size: int,
    redundancy: int = 4,
    retries: int = 50,
) -> np.ndarray:
    n_classes = int(n_classes)
    alphabet_size = int(alphabet_size)
    if n_classes < 2:
        raise ValueError("ECOC requires at least two classes.")
    if n_classes <= alphabet_size:
        return np.arange(n_classes, dtype=np.int64)[None, :]

    rest_code = alphabet_size - 1
    row_count = ecoc_row_count(n_classes, alphabet_size=alphabet_size, redundancy=redundancy)
    master_rng = np.random.RandomState(int(seed) % (2**32 - 1))
    codes = np.arange(alphabet_size - 1, dtype=np.int64)
    for _ in range(max(1, int(retries))):
        rng = np.random.RandomState(int(master_rng.randint(0, 2**31 - 1)))
        codebook = np.full((row_count, n_classes), rest_code, dtype=np.int64)
        coverage = np.zeros(n_classes, dtype=np.int64)
        for row_idx in range(row_count):
            assignable = min(int(codes.size), n_classes)
            noisy_coverage = coverage.astype(np.float64) + rng.uniform(0.0, 0.1, size=n_classes)
            chosen_classes = np.argsort(noisy_coverage)[:assignable]
            shuffled_codes = rng.permutation(codes)[:assignable]
            codebook[row_idx, chosen_classes] = shuffled_codes
            coverage[chosen_classes] += 1
        if bool((coverage > 0).all()):
            return codebook
    raise RuntimeError("Failed to generate a covered ECOC codebook.")


def aggregate_ecoc_logits(
    row_probabilities: np.ndarray,
    codebook: np.ndarray,
    *,
    alphabet_size: int,
    mask_rest: bool = True,
) -> np.ndarray:
    probabilities = np.asarray(row_probabilities, dtype=np.float64)
    codebook = np.asarray(codebook, dtype=np.int64)
    if probabilities.ndim != 3:
        raise RuntimeError(f"ECOC probabilities must be 3D, got shape {probabilities.shape}.")
    if codebook.ndim != 2:
        raise RuntimeError(f"ECOC codebook must be 2D, got shape {codebook.shape}.")
    if probabilities.shape[0] != codebook.shape[0]:
        raise RuntimeError("ECOC row probability count does not match codebook rows.")
    if probabilities.shape[2] < int(alphabet_size):
        raise RuntimeError("ECOC row probabilities are narrower than the configured alphabet.")

    row_count, query_count, _ = probabilities.shape
    class_count = int(codebook.shape[1])
    gather_idx = np.broadcast_to(codebook[:, None, :], (row_count, query_count, class_count))
    gathered = np.take_along_axis(probabilities[:, :, : int(alphabet_size)], gather_idx, axis=2)
    logs = np.log(np.clip(gathered, 1.0e-12, 1.0))
    row_weights = np.ones((row_count, 1), dtype=np.float64)
    if mask_rest:
        rest_code = int(alphabet_size) - 1
        class_mask = (codebook != rest_code).astype(np.float64)
        weighted_logs = (
            np.where(class_mask[:, None, :].astype(bool), logs, 0.0) * row_weights[:, None, :]
        )
        sum_logs = weighted_logs.sum(axis=0)
        effective_weights = (class_mask * row_weights).sum(axis=0)
        logits = np.full((query_count, class_count), -1.0e9, dtype=np.float64)
        valid = effective_weights > 0.0
        if bool(np.any(valid)):
            logits[:, valid] = sum_logs[:, valid] / effective_weights[valid][None, :]
    else:
        weighted_logs = logs * row_weights[:, None, :]
        logits = weighted_logs.sum(axis=0) / max(float(row_weights.sum()), 1.0)
    return logits.astype(np.float32, copy=False)
