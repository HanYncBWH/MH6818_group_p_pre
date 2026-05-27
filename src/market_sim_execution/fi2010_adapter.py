from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence, TextIO

import numpy as np

from .features import build_training_windows, compute_microstructure_features
from .types import LOBSnapshot

FI2010_LOB_FEATURE_COUNT = 40
FI2010_TOTAL_FEATURE_COUNT = 144
FI2010_LABEL_COUNT = 5


@dataclass(frozen=True)
class FI2010LoadResult:
    """Loaded FI-2010 matrix after orientation normalisation."""

    samples: np.ndarray
    all_features: np.ndarray
    labels: Optional[np.ndarray]
    source_path: Optional[str]
    source_type: str
    original_shape: tuple[int, int]
    interpreted_shape: tuple[int, int]
    orientation: str


def detect_fi2010_orientation(matrix: np.ndarray) -> str:
    """Infer whether FI-2010 records are stored as rows or columns.

    The public FI-2010 text files are commonly used as matrices where feature rows
    are transposed into sample rows before modelling. This detector handles both
    that layout and ordinary CSV-style sample rows.
    """

    if matrix.ndim != 2:
        raise ValueError("FI-2010 matrix must be two-dimensional")
    rows, cols = matrix.shape
    if rows < FI2010_LOB_FEATURE_COUNT and cols < FI2010_LOB_FEATURE_COUNT:
        raise ValueError("matrix does not contain the 40 FI-2010 LOB features")
    known_feature_row_counts = {
        FI2010_LOB_FEATURE_COUNT,
        FI2010_LOB_FEATURE_COUNT + FI2010_LABEL_COUNT,
        FI2010_TOTAL_FEATURE_COUNT,
        FI2010_TOTAL_FEATURE_COUNT + FI2010_LABEL_COUNT,
    }
    if rows in known_feature_row_counts and cols not in known_feature_row_counts:
        return "features_as_rows"
    if cols in known_feature_row_counts and rows not in known_feature_row_counts:
        return "samples_as_rows"
    if rows <= 200 and cols > rows:
        return "features_as_rows"
    if cols <= 200 and rows >= cols:
        return "samples_as_rows"
    if rows >= FI2010_LOB_FEATURE_COUNT and cols > FI2010_LOB_FEATURE_COUNT:
        return "features_as_rows"
    return "samples_as_rows"


def load_fi2010_text(
    path: str | Path,
    max_samples: Optional[int] = None,
    orientation: str = "auto",
    source_type: str = "local_fi2010_file",
) -> FI2010LoadResult:
    """Load a FI-2010 `.txt` matrix and return rows as samples.

    The official FI-2010 files contain 144 feature rows followed by five label
    rows. This adapter keeps all 144 features in `all_features`, while `samples`
    exposes the first 40 LOB price/volume features used by this project.
    """

    source_path = Path(path)
    if max_samples is not None and orientation in {"auto", "features_as_rows"}:
        with source_path.open("r", encoding="utf-8", errors="replace") as file:
            matrix = _load_features_as_rows_partial(file, max_columns=max_samples)
        orientation = "features_as_rows"
    else:
        matrix = np.loadtxt(source_path, dtype=float)
    return load_fi2010_array(
        matrix=matrix,
        max_samples=max_samples,
        orientation=orientation,
        source_path=str(source_path),
        source_type=source_type,
    )


def _load_features_as_rows_partial(file: TextIO, max_columns: Optional[int]) -> np.ndarray:
    rows: list[list[float]] = []
    max_feature_rows = FI2010_TOTAL_FEATURE_COUNT + FI2010_LABEL_COUNT
    for line in file:
        stripped = line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if max_columns is not None:
            tokens = tokens[:max_columns]
        rows.append([float(token) for token in tokens])
        if len(rows) >= max_feature_rows:
            break
    if not rows:
        raise ValueError("FI-2010 text stream is empty")
    min_width = min(len(row) for row in rows)
    if min_width == 0:
        raise ValueError("FI-2010 text stream contains empty rows")
    return np.asarray([row[:min_width] for row in rows], dtype=float)


def find_fi2010_zip_member(
    zip_path: str | Path,
    prefer_no_auction: bool = True,
    prefer_decpre: bool = True,
    prefer_testing: bool = True,
) -> Optional[str]:
    with zipfile.ZipFile(zip_path) as archive:
        members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".txt") and "Dst_" in Path(name).name
        ]
    if not members:
        return None

    def score(name: str) -> tuple[int, int, int, int, str]:
        lowered = name.lower()
        return (
            0 if (prefer_no_auction and "noauction" in lowered) else 1,
            0 if (prefer_decpre and "decpre" in lowered) else 1,
            0 if (prefer_testing and "testing" in lowered) else 1,
            0 if "cf_7" in lowered else 1,
            name,
        )

    return sorted(members, key=score)[0]


def load_fi2010_zip(
    zip_path: str | Path,
    member_name: Optional[str] = None,
    max_samples: Optional[int] = 2_000,
) -> FI2010LoadResult:
    zip_path = Path(zip_path)
    selected_member = member_name or find_fi2010_zip_member(zip_path)
    if selected_member is None:
        raise ValueError(f"No FI-2010 .txt member found in {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(selected_member) as binary_file:
            text_file = (line.decode("utf-8", errors="replace") for line in binary_file)
            rows: list[list[float]] = []
            max_feature_rows = FI2010_TOTAL_FEATURE_COUNT + FI2010_LABEL_COUNT
            for line in text_file:
                stripped = line.strip()
                if not stripped:
                    continue
                tokens = stripped.split()
                if max_samples is not None:
                    tokens = tokens[:max_samples]
                rows.append([float(token) for token in tokens])
                if len(rows) >= max_feature_rows:
                    break
    matrix = np.asarray(rows, dtype=float)
    return load_fi2010_array(
        matrix,
        orientation="features_as_rows",
        source_path=f"{zip_path}!{selected_member}",
        source_type="local_fi2010_zip_member",
    )


def load_fi2010_array(
    matrix: np.ndarray,
    max_samples: Optional[int] = None,
    orientation: str = "auto",
    source_path: Optional[str] = None,
    source_type: str = "in_memory_fi2010_matrix",
) -> FI2010LoadResult:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("FI-2010 matrix must be two-dimensional")
    inferred = detect_fi2010_orientation(matrix) if orientation == "auto" else orientation
    if inferred not in {"features_as_rows", "samples_as_rows"}:
        raise ValueError("orientation must be auto, features_as_rows, or samples_as_rows")

    sample_rows = matrix.T if inferred == "features_as_rows" else matrix
    if sample_rows.shape[1] < FI2010_LOB_FEATURE_COUNT:
        raise ValueError("FI-2010 sample rows must contain at least 40 LOB feature columns")
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        sample_rows = sample_rows[:max_samples]

    feature_end = (
        FI2010_TOTAL_FEATURE_COUNT
        if sample_rows.shape[1] >= FI2010_TOTAL_FEATURE_COUNT
        else min(sample_rows.shape[1], FI2010_LOB_FEATURE_COUNT)
    )
    all_features = sample_rows[:, :feature_end].copy()
    samples = sample_rows[:, :FI2010_LOB_FEATURE_COUNT].copy()
    labels = None
    if sample_rows.shape[1] >= FI2010_TOTAL_FEATURE_COUNT + FI2010_LABEL_COUNT:
        labels = sample_rows[
            :, FI2010_TOTAL_FEATURE_COUNT : FI2010_TOTAL_FEATURE_COUNT + FI2010_LABEL_COUNT
        ].copy()
    elif sample_rows.shape[1] >= FI2010_LOB_FEATURE_COUNT + FI2010_LABEL_COUNT:
        labels = sample_rows[:, -FI2010_LABEL_COUNT:].copy()

    return FI2010LoadResult(
        samples=samples,
        all_features=all_features,
        labels=labels,
        source_path=source_path,
        source_type=source_type,
        original_shape=tuple(matrix.shape),
        interpreted_shape=tuple(sample_rows.shape),
        orientation=inferred,
    )


def _level_values(row: Sequence[float], level: int) -> tuple[float, float, float, float]:
    offset = level * 4
    ask_price = float(row[offset])
    ask_size = abs(float(row[offset + 1]))
    bid_price = float(row[offset + 2])
    bid_size = abs(float(row[offset + 3]))
    return ask_price, ask_size, bid_price, bid_size


def _is_raw_book_valid(row: Sequence[float], levels: int) -> bool:
    try:
        asks = []
        bids = []
        for level in range(levels):
            ask_price, ask_size, bid_price, bid_size = _level_values(row, level)
            asks.append(ask_price)
            bids.append(bid_price)
            if ask_price <= 0 or bid_price <= 0 or ask_size <= 0 or bid_size <= 0:
                return False
        if bids[0] >= asks[0]:
            return False
        return True
    except (IndexError, ValueError):
        return False


def fi2010_row_to_snapshot(
    row: Sequence[float],
    timestamp: int,
    levels: int = 10,
    price_mode: str = "auto",
) -> LOBSnapshot:
    """Convert one FI-2010 feature row into a `LOBSnapshot`.

    `price_mode="raw"` uses the feature prices directly. `price_mode="relative"`
    maps normalised FI-2010 features into a canonical positive price ladder, which
    is useful for FI-2010 normalised files where raw price units are not tradable
    exchange prices. `auto` uses raw prices only when the book is mechanically valid.
    """

    if levels <= 0 or levels > 10:
        raise ValueError("levels must be in [1, 10]")
    if price_mode not in {"auto", "raw", "relative"}:
        raise ValueError("price_mode must be auto, raw, or relative")

    if price_mode == "raw" or (price_mode == "auto" and _is_raw_book_valid(row, levels)):
        ask_prices = []
        ask_sizes = []
        bid_prices = []
        bid_sizes = []
        for level in range(levels):
            ask_price, ask_size, bid_price, bid_size = _level_values(row, level)
            ask_prices.append(ask_price)
            ask_sizes.append(max(ask_size, 1.0))
            bid_prices.append(bid_price)
            bid_sizes.append(max(bid_size, 1.0))
        return LOBSnapshot(
            timestamp=timestamp,
            bid_prices=tuple(bid_prices),
            ask_prices=tuple(ask_prices),
            bid_sizes=tuple(bid_sizes),
            ask_sizes=tuple(ask_sizes),
            last_trade_price=(bid_prices[0] + ask_prices[0]) / 2.0,
        )

    raw_values = [float(value) for value in row[: FI2010_LOB_FEATURE_COUNT]]
    center = sum(raw_values[0::2]) / max(len(raw_values[0::2]), 1)
    mid_price = 100.0 + max(-5.0, min(5.0, center * 0.01))
    top_ask, top_ask_size, top_bid, top_bid_size = _level_values(row, 0)
    spread_signal = abs(top_ask - top_bid)
    spread = max(0.01, min(0.25, spread_signal * 0.01))
    tick = max(0.01, spread / 2.0)

    ask_prices = [mid_price + spread / 2.0 + tick * level for level in range(levels)]
    bid_prices = [mid_price - spread / 2.0 - tick * level for level in range(levels)]
    ask_sizes = []
    bid_sizes = []
    for level in range(levels):
        _, ask_size, _, bid_size = _level_values(row, level)
        ask_sizes.append(max(1.0, abs(ask_size)))
        bid_sizes.append(max(1.0, abs(bid_size)))
    if top_ask_size > 0:
        ask_sizes[0] = max(1.0, abs(top_ask_size))
    if top_bid_size > 0:
        bid_sizes[0] = max(1.0, abs(top_bid_size))

    return LOBSnapshot(
        timestamp=timestamp,
        bid_prices=tuple(bid_prices),
        ask_prices=tuple(ask_prices),
        bid_sizes=tuple(bid_sizes),
        ask_sizes=tuple(ask_sizes),
        last_trade_price=mid_price,
    )


def fi2010_samples_to_snapshots(
    samples: np.ndarray,
    levels: int = 10,
    max_snapshots: Optional[int] = None,
    price_mode: str = "auto",
) -> List[LOBSnapshot]:
    if max_snapshots is not None and max_snapshots <= 0:
        raise ValueError("max_snapshots must be positive")
    rows = samples[:max_snapshots] if max_snapshots is not None else samples
    return [
        fi2010_row_to_snapshot(row=row, timestamp=index + 1, levels=levels, price_mode=price_mode)
        for index, row in enumerate(rows)
    ]


def summarize_fi2010_loaded_data(
    loaded: FI2010LoadResult,
    levels: int = 10,
    max_snapshots: Optional[int] = 5_000,
) -> Mapping[str, object]:
    snapshots = fi2010_samples_to_snapshots(
        loaded.samples,
        levels=levels,
        max_snapshots=max_snapshots,
        price_mode="auto",
    )
    spreads = [snapshot.spread for snapshot in snapshots]
    mids = [snapshot.mid_price for snapshot in snapshots]
    depths = [sum(snapshot.bid_sizes) + sum(snapshot.ask_sizes) for snapshot in snapshots]
    imbalances = [
        compute_microstructure_features(snapshot)["order_imbalance"] for snapshot in snapshots
    ]
    returns = []
    for previous, current in zip(mids, mids[1:]):
        if previous > 0 and current > 0:
            returns.append(math.log(current / previous))
    volatility_bps = (
        math.sqrt(sum(value * value for value in returns) / len(returns)) * 10_000
        if returns
        else 0.0
    )
    label_distribution = {}
    if loaded.labels is not None:
        horizon_labels = loaded.labels[:, -1]
        unique, counts = np.unique(horizon_labels.astype(int), return_counts=True)
        label_distribution = {str(int(label)): int(count) for label, count in zip(unique, counts)}

    return {
        "source_type": loaded.source_type,
        "source_path": loaded.source_path,
        "original_shape": list(loaded.original_shape),
        "interpreted_shape": list(loaded.interpreted_shape),
        "orientation": loaded.orientation,
        "sample_count": int(loaded.samples.shape[0]),
        "total_feature_count_loaded": int(loaded.all_features.shape[1]),
        "lob_feature_count_used": int(loaded.samples.shape[1]),
        "label_count": int(0 if loaded.labels is None else loaded.labels.shape[1]),
        "snapshot_count_used": len(snapshots),
        "mean_mid_price": float(np.mean(mids)) if mids else 0.0,
        "mean_spread": float(np.mean(spreads)) if spreads else 0.0,
        "median_spread": float(np.median(spreads)) if spreads else 0.0,
        "mean_relative_spread_bps": float(
            np.mean([(spread / mid) * 10_000 for spread, mid in zip(spreads, mids)])
        )
        if spreads
        else 0.0,
        "mean_total_depth": float(np.mean(depths)) if depths else 0.0,
        "mean_order_imbalance": float(np.mean(imbalances)) if imbalances else 0.0,
        "std_order_imbalance": float(np.std(imbalances)) if imbalances else 0.0,
        "realized_volatility_proxy_bps": float(volatility_bps),
        "last_horizon_label_distribution": label_distribution,
    }


def build_windows_from_fi2010(
    loaded: FI2010LoadResult,
    lookback: int = 10,
    horizon: int = 5,
    levels: int = 10,
    max_snapshots: Optional[int] = 2_000,
) -> Mapping[str, object]:
    """Build leakage-safe sequence windows from FI-2010 snapshots.

    FI-2010 does not provide explicit add/cancel/trade messages, so this adapter
    builds LOB-state windows with an empty order-event channel.
    """

    snapshots = fi2010_samples_to_snapshots(
        loaded.samples,
        levels=levels,
        max_snapshots=max_snapshots,
        price_mode="auto",
    )
    windows = build_training_windows(snapshots=snapshots, events=[], lookback=lookback, horizon=horizon)
    preview = []
    for snapshot in snapshots[: min(5, len(snapshots))]:
        features = compute_microstructure_features(snapshot)
        preview.append(
            {
                "timestamp": snapshot.timestamp,
                "mid_price": features["mid_price"],
                "spread": features["spread"],
                "relative_spread_bps": features["relative_spread_bps"],
                "total_depth": features["total_depth"],
                "order_imbalance": features["order_imbalance"],
            }
        )
    return {
        "lookback": lookback,
        "horizon": horizon,
        "snapshot_count": len(snapshots),
        "window_count": len(windows),
        "feature_preview": preview,
    }


def create_demo_fi2010_matrix(sample_count: int = 120, seed: int = 6818) -> np.ndarray:
    """Create a small FI-2010-format fixture for environments without the full file."""

    rng = np.random.default_rng(seed)
    rows = []
    for index in range(sample_count):
        mid = 100.0 + 0.03 * math.sin(index / 8.0) + 0.002 * index
        spread = 0.02 + 0.005 * (1.0 + math.sin(index / 13.0))
        imbalance_wave = math.sin(index / 10.0)
        features = []
        for level in range(10):
            ask_price = mid + spread / 2.0 + 0.01 * level
            bid_price = mid - spread / 2.0 - 0.01 * level
            base_size = 1_000 + 50 * level + rng.normal(0, 15)
            ask_size = max(100.0, base_size * (1.0 - 0.12 * imbalance_wave))
            bid_size = max(100.0, base_size * (1.0 + 0.12 * imbalance_wave))
            features.extend([ask_price, ask_size, bid_price, bid_size])
        if index < sample_count / 3:
            label = 1
        elif index < 2 * sample_count / 3:
            label = 2
        else:
            label = 3
        labels = [label, label, label, label, label]
        rows.append(features + labels)
    # Match the common FI-2010 text layout: features/labels as rows, samples as columns.
    return np.asarray(rows, dtype=float).T


def find_fi2010_file(search_roots: Iterable[str | Path]) -> Optional[Path]:
    candidate_names = [
        "Train_Dst_NoAuction_DecPre_CF_1.txt",
        "Test_Dst_NoAuction_DecPre_CF_1.txt",
        "Train_Dst_NoAuction_DecPre_CF_2.txt",
        "Test_Dst_NoAuction_DecPre_CF_2.txt",
        "Train_Dst_NoAuction_DecPre_CF_3.txt",
        "Test_Dst_NoAuction_DecPre_CF_3.txt",
        "Train_Dst_NoAuction_DecPre_CF_4.txt",
        "Test_Dst_NoAuction_DecPre_CF_4.txt",
        "Train_Dst_NoAuction_DecPre_CF_5.txt",
        "Test_Dst_NoAuction_DecPre_CF_5.txt",
        "Train_Dst_NoAuction_DecPre_CF_6.txt",
        "Test_Dst_NoAuction_DecPre_CF_6.txt",
        "Train_Dst_NoAuction_DecPre_CF_7.txt",
        "Test_Dst_NoAuction_DecPre_CF_7.txt",
        "Train_Dst_NoAuction_DecPre_CF_8.txt",
        "Test_Dst_NoAuction_DecPre_CF_8.txt",
        "Train_Dst_NoAuction_DecPre_CF_9.txt",
        "Test_Dst_NoAuction_DecPre_CF_9.txt",
    ]
    for root in search_roots:
        root_path = Path(root)
        for name in candidate_names:
            direct = root_path / name
            if direct.exists():
                return direct
        matches = sorted(root_path.glob("*Dst_NoAuction*CF*.txt")) if root_path.exists() else []
        if matches:
            return matches[0]
    return None
