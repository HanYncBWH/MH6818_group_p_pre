from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .fi2010_adapter import FI2010LoadResult, fi2010_samples_to_snapshots


def chronological_train_test_split(
    features: np.ndarray,
    labels: np.ndarray,
    train_fraction: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same sample count")
    split = int(len(features) * train_fraction)
    if split <= 0 or split >= len(features):
        raise ValueError("train_fraction creates an empty train or test split")
    return features[:split], features[split:], labels[:split], labels[split:]


def standardize_train_test(
    train_features: np.ndarray,
    test_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (train_features - mean) / std, (test_features - mean) / std


def majority_class_predict(train_labels: np.ndarray, test_count: int) -> np.ndarray:
    values, counts = np.unique(train_labels.astype(int), return_counts=True)
    majority = values[np.argmax(counts)]
    return np.full(test_count, majority, dtype=int)


def nearest_centroid_predict(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
) -> np.ndarray:
    labels = np.unique(train_labels.astype(int))
    centroids = []
    for label in labels:
        centroids.append(train_features[train_labels.astype(int) == label].mean(axis=0))
    centroid_matrix = np.vstack(centroids)
    distances = ((test_features[:, None, :] - centroid_matrix[None, :, :]) ** 2).sum(axis=2)
    return labels[np.argmin(distances, axis=1)]


def confusion_matrix(
    actual: Sequence[int],
    predicted: Sequence[int],
    labels: Sequence[int],
) -> np.ndarray:
    label_to_index = {int(label): index for index, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for true_label, predicted_label in zip(actual, predicted):
        matrix[label_to_index[int(true_label)], label_to_index[int(predicted_label)]] += 1
    return matrix


def classification_report(
    actual: np.ndarray,
    predicted: np.ndarray,
    labels: Sequence[int] = (1, 2, 3),
) -> Mapping[str, object]:
    actual = actual.astype(int)
    predicted = predicted.astype(int)
    matrix = confusion_matrix(actual, predicted, labels)
    accuracy = float((actual == predicted).mean()) if len(actual) else 0.0
    per_class = {}
    f1_scores = []
    for index, label in enumerate(labels):
        tp = float(matrix[index, index])
        fp = float(matrix[:, index].sum() - matrix[index, index])
        fn = float(matrix[index, :].sum() - matrix[index, index])
        support = int(matrix[index, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_scores.append(f1)
        per_class[str(label)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "labels": [int(label) for label in labels],
    }


def run_fi2010_market_state_baseline(
    loaded: FI2010LoadResult,
    horizon_index: int = -1,
    train_fraction: float = 0.7,
    use_all_features: bool = True,
) -> Mapping[str, object]:
    if loaded.labels is None:
        raise ValueError("FI-2010 labels are required for baseline evaluation")
    features = loaded.all_features if use_all_features else loaded.samples
    labels = loaded.labels[:, horizon_index].astype(int)
    train_x, test_x, train_y, test_y = chronological_train_test_split(
        features,
        labels,
        train_fraction=train_fraction,
    )
    train_x_scaled, test_x_scaled = standardize_train_test(train_x, test_x)
    majority_predictions = majority_class_predict(train_y, len(test_y))
    centroid_predictions = nearest_centroid_predict(train_x_scaled, train_y, test_x_scaled)
    return {
        "horizon_index": horizon_index,
        "feature_set": "all_144_features" if use_all_features else "first_40_lob_features",
        "train_fraction": train_fraction,
        "train_samples": int(len(train_y)),
        "test_samples": int(len(test_y)),
        "train_label_distribution": _distribution(train_y),
        "test_label_distribution": _distribution(test_y),
        "majority_baseline": classification_report(test_y, majority_predictions),
        "nearest_centroid_baseline": classification_report(test_y, centroid_predictions),
    }


def compute_fi2010_market_state_series(
    loaded: FI2010LoadResult,
    max_samples: int = 10_000,
) -> Mapping[str, object]:
    snapshots = fi2010_samples_to_snapshots(
        loaded.samples,
        max_snapshots=max_samples,
        price_mode="auto",
    )
    mids = np.asarray([snapshot.mid_price for snapshot in snapshots], dtype=float)
    spreads = np.asarray([snapshot.spread for snapshot in snapshots], dtype=float)
    relative_spreads = np.divide(spreads, mids, out=np.zeros_like(spreads), where=mids != 0) * 10_000
    depths = np.asarray(
        [sum(snapshot.bid_sizes) + sum(snapshot.ask_sizes) for snapshot in snapshots],
        dtype=float,
    )
    imbalances = np.asarray(
        [
            (sum(snapshot.bid_sizes) - sum(snapshot.ask_sizes))
            / max(sum(snapshot.bid_sizes) + sum(snapshot.ask_sizes), 1.0)
            for snapshot in snapshots
        ],
        dtype=float,
    )
    returns_bps = np.diff(np.log(np.maximum(mids, 1e-12))) * 10_000 if len(mids) > 1 else np.array([])
    return {
        "mid_price": mids.tolist(),
        "relative_spread_bps": relative_spreads.tolist(),
        "total_depth": depths.tolist(),
        "order_imbalance": imbalances.tolist(),
        "mid_return_bps": returns_bps.tolist(),
    }


def _distribution(values: np.ndarray) -> Mapping[str, int]:
    unique, counts = np.unique(values.astype(int), return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(unique, counts)}

