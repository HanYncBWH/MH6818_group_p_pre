from __future__ import annotations

import math
from typing import Iterable, List, Mapping, Sequence

from .types import LOBSnapshot, OrderEvent


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator else default


def _realized_volatility_bps(events: Sequence[OrderEvent]) -> float:
    trade_prices = [event.price for event in events if event.event_type == "trade" and event.price]
    if len(trade_prices) < 2:
        return 0.0
    returns = []
    for previous, current in zip(trade_prices, trade_prices[1:]):
        if previous > 0:
            returns.append(math.log(current / previous))
    if not returns:
        return 0.0
    mean_return = sum(returns) / len(returns)
    variance = sum((value - mean_return) ** 2 for value in returns) / len(returns)
    return math.sqrt(variance) * 10_000


def compute_microstructure_features(
    snapshot: LOBSnapshot,
    recent_events: Iterable[OrderEvent] = (),
) -> Mapping[str, float]:
    """Convert a limit-order-book snapshot and past events into model-ready features."""

    events = sorted(recent_events, key=lambda event: event.timestamp)
    bid_depth = sum(snapshot.bid_sizes)
    ask_depth = sum(snapshot.ask_sizes)
    total_depth = bid_depth + ask_depth
    top_bid_size = snapshot.bid_sizes[0]
    top_ask_size = snapshot.ask_sizes[0]
    top_depth = top_bid_size + top_ask_size

    signed_trade_flow = sum(
        (1 if event.side == "buy" else -1) * event.size
        for event in events
        if event.event_type in {"trade", "inject"}
    )
    signed_cancel_flow = sum(
        (1 if event.side == "sell" else -1) * event.size
        for event in events
        if event.event_type == "cancel"
    )
    trade_volume = sum(event.size for event in events if event.event_type == "trade")
    cancel_volume = sum(event.size for event in events if event.event_type == "cancel")
    add_volume = sum(event.size for event in events if event.event_type == "add")

    microprice = _safe_div(
        snapshot.best_ask * top_bid_size + snapshot.best_bid * top_ask_size,
        top_depth,
        snapshot.mid_price,
    )

    return {
        "as_of_timestamp": float(snapshot.timestamp),
        "mid_price": snapshot.mid_price,
        "spread": snapshot.spread,
        "relative_spread_bps": _safe_div(snapshot.spread, snapshot.mid_price) * 10_000,
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
        "total_depth": total_depth,
        "top_depth": top_depth,
        "order_imbalance": _safe_div(bid_depth - ask_depth, total_depth),
        "top_order_imbalance": _safe_div(top_bid_size - top_ask_size, top_depth),
        "microprice": microprice,
        "microprice_deviation_bps": _safe_div(microprice - snapshot.mid_price, snapshot.mid_price) * 10_000,
        "signed_trade_flow": signed_trade_flow,
        "signed_cancel_flow": signed_cancel_flow,
        "trade_volume": trade_volume,
        "cancel_volume": cancel_volume,
        "add_volume": add_volume,
        "cancel_to_add_ratio": _safe_div(cancel_volume, add_volume),
        "realized_volatility_bps": _realized_volatility_bps(events),
        "event_count": float(len(events)),
    }


def sequence_to_model_input(
    snapshots: Sequence[LOBSnapshot],
    events: Sequence[OrderEvent],
    lookback: int,
) -> List[Mapping[str, float]]:
    """Build an ordered context window without using events after each snapshot timestamp."""

    if lookback <= 0:
        raise ValueError("lookback must be positive")
    ordered_snapshots = sorted(snapshots, key=lambda snapshot: snapshot.timestamp)[-lookback:]
    ordered_events = sorted(events, key=lambda event: event.timestamp)
    encoded = []
    for snapshot in ordered_snapshots:
        past_events = [event for event in ordered_events if event.timestamp <= snapshot.timestamp]
        encoded.append(compute_microstructure_features(snapshot, past_events))
    return encoded


def build_training_windows(
    snapshots: Sequence[LOBSnapshot],
    events: Sequence[OrderEvent],
    lookback: int,
    horizon: int,
) -> List[Mapping[str, object]]:
    """Create supervised next-trajectory windows for foundation-model pretraining."""

    if lookback <= 0:
        raise ValueError("lookback must be positive")
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    ordered_snapshots = sorted(snapshots, key=lambda snapshot: snapshot.timestamp)
    windows: List[Mapping[str, object]] = []
    for end_index in range(lookback - 1, len(ordered_snapshots) - horizon):
        context_snapshots = ordered_snapshots[end_index - lookback + 1 : end_index + 1]
        target_snapshots = ordered_snapshots[end_index + 1 : end_index + horizon + 1]
        as_of_timestamp = ordered_snapshots[end_index].timestamp
        context = sequence_to_model_input(context_snapshots, events, lookback)
        target = [
            compute_microstructure_features(
                target_snapshot,
                [event for event in events if event.timestamp <= target_snapshot.timestamp],
            )
            for target_snapshot in target_snapshots
        ]
        windows.append(
            {
                "as_of_timestamp": as_of_timestamp,
                "context": context,
                "target": target,
                "target_start_timestamp": target_snapshots[0].timestamp,
                "target_end_timestamp": target_snapshots[-1].timestamp,
            }
        )
    return windows

