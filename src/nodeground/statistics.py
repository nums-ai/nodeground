"""Compute ranking statistics, pairwise outcomes and dataset-bootstrap intervals."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean
from types import SimpleNamespace as ResultRow

import numpy as np
from sklearn.linear_model import LogisticRegression

_ELO_INIT_RATING = 1000.0


_ELO_SCALE = 400.0


_ELO_BOOTSTRAP_ROUNDS = 200


_ELO_BOOTSTRAP_SEED = 0


_ELO_CALIBRATION_KEY = ("supervised", "gcn", "default")


_IMPROVABILITY_BOOTSTRAP_ROUNDS = 100


_IMPROVABILITY_BOOTSTRAP_SEED = 0


def _improvability(metric: float, *, best_metric: float) -> float:
    error = max(0.0, 1.0 - float(metric))
    best_error = max(0.0, 1.0 - float(best_metric))
    if error <= 1e-12 or best_error >= error:
        return 0.0
    return 100.0 * (error - best_error) / error


def _iterative_elo_fallback(
    battles: Sequence[tuple[int, int, float, float, int]],
    *,
    num_points: int,
) -> np.ndarray:
    """Match TabArena's deterministic fallback for a degenerate MLE draw."""
    ratings = np.full(num_points, _ELO_INIT_RATING, dtype=float)
    rng = np.random.default_rng(0)
    for _ in range(10):
        for battle_index in rng.permutation(len(battles)):
            left, right, score, weight, _dataset_index = battles[int(battle_index)]
            expected = 1.0 / (1.0 + 10.0 ** ((ratings[right] - ratings[left]) / _ELO_SCALE))
            change = weight * (score - expected)
            ratings[left] += change
            ratings[right] -= change
    return ratings


def _fit_mle_elo(
    battles: Sequence[tuple[int, int, float, float, int]],
    *,
    num_points: int,
) -> np.ndarray:
    """Fit TabArena's pair-compressed Bradley-Terry logistic model."""
    effective_wins: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for left, right, score, weight, _dataset_index in battles:
        effective_wins[(left, right)][0] += weight * score
        effective_wins[(left, right)][1] += weight * (1.0 - score)

    features: list[np.ndarray] = []
    targets: list[float] = []
    sample_weights: list[float] = []
    for (left, right), (left_wins, right_wins) in effective_wins.items():
        row = np.zeros(num_points, dtype=float)
        row[left] = math.log(10.0)
        row[right] = -math.log(10.0)
        if left_wins > 0.0:
            features.append(row)
            targets.append(1.0)
            sample_weights.append(left_wins)
        if right_wins > 0.0:
            features.append(row)
            targets.append(0.0)
            sample_weights.append(right_wins)

    if len(set(targets)) < 2:
        return _iterative_elo_fallback(battles, num_points=num_points)

    model = LogisticRegression(fit_intercept=False, C=1e6, max_iter=1000)
    model.fit(np.vstack(features), np.asarray(targets), sample_weight=np.asarray(sample_weights))
    return _ELO_INIT_RATING + _ELO_SCALE * model.coef_[0]


def _elo_ratings(
    included_by_point: Mapping[tuple[str, str, str], Sequence[ResultRow]],
    point_keys: Sequence[tuple[str, str, str]],
    run_keys: Sequence[tuple[str, int]],
) -> tuple[
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], float],
    tuple[str, str, str] | None,
]:
    """Compute order-independent TabArena-style MLE Elo and task-bootstrap CI."""
    point_index = {key: index for index, key in enumerate(point_keys)}
    values = {
        key: {(row.dataset, row.index): row.test_metric for row in rows}
        for key, rows in included_by_point.items()
    }
    datasets = sorted({dataset for dataset, _index in run_keys})
    dataset_index = {dataset: index for index, dataset in enumerate(datasets)}
    splits_per_dataset: dict[str, int] = defaultdict(int)
    for dataset, _index in run_keys:
        splits_per_dataset[dataset] += 1

    battles: list[tuple[int, int, float, float, int]] = []
    for dataset, index in sorted(run_keys):
        weight = 1.0 / splits_per_dataset[dataset]
        run_key = (dataset, index)
        for position, left in enumerate(point_keys):
            left_value = values[left][run_key]
            for right in point_keys[position + 1 :]:
                right_value = values[right][run_key]
                score = 1.0 if left_value > right_value else 0.0 if left_value < right_value else 0.5
                battles.append(
                    (point_index[left], point_index[right], score, weight, dataset_index[dataset])
                )

    point_estimate = _fit_mle_elo(battles, num_points=len(point_keys))
    rng = np.random.default_rng(_ELO_BOOTSTRAP_SEED)
    bootstrap = np.empty((_ELO_BOOTSTRAP_ROUNDS, len(point_keys)), dtype=float)
    for round_index in range(_ELO_BOOTSTRAP_ROUNDS):
        sampled = rng.choice(len(datasets), size=len(datasets), replace=True)
        multiplicities = np.bincount(sampled, minlength=len(datasets))
        sampled_battles = [
            (left, right, score, weight * multiplicities[task], task)
            for left, right, score, weight, task in battles
        ]
        bootstrap[round_index] = _fit_mle_elo(sampled_battles, num_points=len(point_keys))

    lower = np.quantile(bootstrap, 0.025, axis=0)
    upper = np.quantile(bootstrap, 0.975, axis=0)
    calibration_key = _ELO_CALIBRATION_KEY if _ELO_CALIBRATION_KEY in point_index else None
    offset = (
        _ELO_INIT_RATING - point_estimate[point_index[calibration_key]]
        if calibration_key is not None
        else 0.0
    )
    ratings = point_estimate + offset
    # TabArena post-calibrates only the center, preserving bootstrap error widths.
    lower_width = np.maximum(0.0, point_estimate - lower)
    upper_width = np.maximum(0.0, upper - point_estimate)
    return (
        {key: float(ratings[index]) for key, index in point_index.items()},
        {key: float(ratings[index] - lower_width[index]) for key, index in point_index.items()},
        {key: float(ratings[index] + upper_width[index]) for key, index in point_index.items()},
        calibration_key,
    )


def _tabarena_metrics(
    included_by_point: Mapping[tuple[str, str, str], Sequence[ResultRow]],
    point_keys: Sequence[tuple[str, str, str]],
    run_keys: Sequence[tuple[str, int]],
) -> tuple[
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], float],
    dict[tuple[tuple[str, str, str], tuple[str, str, str]], float],
]:
    """Match BenchmarkEvaluator.leaderboard(..., average_seeds=False)."""
    values = {
        key: {(row.dataset, row.index): row.test_metric for row in rows}
        for key, rows in included_by_point.items()
    }
    datasets = sorted({dataset for dataset, _index in run_keys})
    rank_per_dataset: dict[tuple[str, str, str], dict[str, list[float]]] = {
        key: defaultdict(list) for key in point_keys
    }
    improvability_per_dataset: dict[tuple[str, str, str], dict[str, list[float]]] = {
        key: defaultdict(list) for key in point_keys
    }
    for dataset, index in sorted(run_keys):
        run_key = (dataset, index)
        run_values = {key: values[key][run_key] for key in point_keys}
        best_metric = max(run_values.values())
        for key, value in run_values.items():
            better = sum(other > value for other in run_values.values())
            tied = sum(other == value for other in run_values.values())
            rank_per_dataset[key][dataset].append(1.0 + better + (tied - 1) / 2.0)
            improvability_per_dataset[key][dataset].append(
                _improvability(value, best_metric=best_metric)
            )

    dataset_ranks = {
        key: {dataset: mean(values) for dataset, values in by_dataset.items()}
        for key, by_dataset in rank_per_dataset.items()
    }
    dataset_improvability = {
        key: {dataset: mean(values) for dataset, values in by_dataset.items()}
        for key, by_dataset in improvability_per_dataset.items()
    }
    ranks = {key: mean(by_dataset.values()) for key, by_dataset in dataset_ranks.items()}
    improvability = {
        key: mean(by_dataset.values()) for key, by_dataset in dataset_improvability.items()
    }

    rng = np.random.default_rng(seed=_IMPROVABILITY_BOOTSTRAP_SEED)
    bootstrap = np.empty((_IMPROVABILITY_BOOTSTRAP_ROUNDS, len(point_keys)), dtype=float)
    for round_index in range(_IMPROVABILITY_BOOTSTRAP_ROUNDS):
        sampled = rng.choice(datasets, size=len(datasets), replace=True)
        for point_index, key in enumerate(point_keys):
            bootstrap[round_index, point_index] = mean(
                dataset_improvability[key][str(dataset)] for dataset in sampled
            )
    improvability_low = {
        key: float(np.quantile(bootstrap[:, point_index], 0.025))
        for point_index, key in enumerate(point_keys)
    }
    improvability_high = {
        key: float(np.quantile(bootstrap[:, point_index], 0.975))
        for point_index, key in enumerate(point_keys)
    }

    num_points = len(point_keys)
    wins_global = np.zeros((num_points, num_points), dtype=np.float32)
    matches_global = np.zeros((num_points, num_points), dtype=np.float32)
    for dataset in datasets:
        dataset_run_keys = [run_key for run_key in sorted(run_keys) if run_key[0] == dataset]
        wins_task = np.zeros_like(wins_global)
        matches_task = np.zeros_like(matches_global)
        for run_key in dataset_run_keys:
            errors = np.asarray([1.0 - values[key][run_key] for key in point_keys])
            wins = (errors[:, None] < errors[None, :]).astype(np.float32)
            ties = (errors[:, None] == errors[None, :]).astype(np.float32)
            block_wins = wins + 0.5 * ties
            np.fill_diagonal(block_wins, 0.0)
            block_matches = np.ones((num_points, num_points), dtype=np.float32)
            np.fill_diagonal(block_matches, 0.0)
            wins_task += block_wins
            matches_task += block_matches
        wins_global += wins_task / len(dataset_run_keys)
        matches_global += matches_task / len(dataset_run_keys)
    with np.errstate(divide="ignore", invalid="ignore"):
        winrate_values = wins_global / matches_global
    np.fill_diagonal(winrate_values, np.nan)
    matrix = {
        (left, right): float(winrate_values[left_index, right_index])
        for left_index, left in enumerate(point_keys)
        for right_index, right in enumerate(point_keys)
    }
    preliminary_winrates = np.nanmean(winrate_values, axis=1)
    winrate_order = np.argsort(-preliminary_winrates)
    sorted_winrates = np.nanmean(
        winrate_values[np.ix_(winrate_order, winrate_order)],
        axis=1,
    )
    average_winrates = np.empty_like(sorted_winrates)
    average_winrates[winrate_order] = sorted_winrates
    winrates = {
        key: float(average_winrates[point_index])
        for point_index, key in enumerate(point_keys)
    }
    return (
        ranks,
        improvability,
        improvability_low,
        improvability_high,
        winrates,
        matrix,
    )


