from market_sim_execution import (
    LOBSnapshot,
    OrderEvent,
    build_training_windows,
    compute_microstructure_features,
    sequence_to_model_input,
)


def _snapshot(timestamp: int, bid_shift: float = 0.0) -> LOBSnapshot:
    return LOBSnapshot(
        timestamp=timestamp,
        bid_prices=(99.99 + bid_shift, 99.98 + bid_shift, 99.97 + bid_shift),
        ask_prices=(100.01 + bid_shift, 100.02 + bid_shift, 100.03 + bid_shift),
        bid_sizes=(5_000, 7_000, 9_000),
        ask_sizes=(4_800, 6_800, 8_800),
        last_trade_price=100.0 + bid_shift,
    )


def test_microstructure_features_are_computed_from_lob_and_order_flow() -> None:
    events = [
        OrderEvent(timestamp=1, event_type="trade", side="buy", size=100, price=100.01),
        OrderEvent(timestamp=2, event_type="cancel", side="sell", size=50, price=100.02),
        OrderEvent(timestamp=3, event_type="add", side="sell", size=200, price=100.03),
    ]

    features = compute_microstructure_features(_snapshot(timestamp=4), events)

    assert features["mid_price"] == 100.0
    assert round(features["relative_spread_bps"], 6) == 2.0
    assert features["signed_trade_flow"] == 100
    assert features["signed_cancel_flow"] == 50
    assert features["cancel_to_add_ratio"] == 0.25
    assert 0 < features["order_imbalance"] < 0.1


def test_sequence_encoder_excludes_future_events_at_each_decision_time() -> None:
    snapshots = [_snapshot(timestamp=10), _snapshot(timestamp=20, bid_shift=0.01)]
    events = [
        OrderEvent(timestamp=9, event_type="trade", side="buy", size=100, price=100.01),
        OrderEvent(timestamp=19, event_type="trade", side="sell", size=25, price=100.00),
        OrderEvent(timestamp=21, event_type="trade", side="buy", size=10_000, price=100.10),
    ]

    encoded = sequence_to_model_input(snapshots, events, lookback=2)

    assert encoded[0]["signed_trade_flow"] == 100
    assert encoded[1]["signed_trade_flow"] == 75
    assert encoded[1]["trade_volume"] == 125


def test_training_windows_keep_context_and_future_targets_separate() -> None:
    snapshots = [_snapshot(timestamp=i * 10, bid_shift=i * 0.01) for i in range(1, 6)]
    events = [
        OrderEvent(timestamp=8, event_type="trade", side="buy", size=50, price=100.0),
        OrderEvent(timestamp=31, event_type="trade", side="sell", size=30, price=100.0),
        OrderEvent(timestamp=49, event_type="trade", side="buy", size=20, price=100.1),
    ]

    windows = build_training_windows(snapshots, events, lookback=2, horizon=2)

    assert len(windows) == 2
    first = windows[0]
    assert first["as_of_timestamp"] == 20
    assert first["target_start_timestamp"] == 30
    assert first["target_end_timestamp"] == 40
    assert first["context"][-1]["as_of_timestamp"] == 20
    assert first["target"][0]["as_of_timestamp"] == 30

