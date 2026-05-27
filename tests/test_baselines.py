from market_sim_execution import (
    ConditionalTrajectoryGenerator,
    LOBSnapshot,
    TradeInstruction,
    compare_foundation_model_to_baselines,
    rows_to_markdown_table,
    visible_book_walk_proxy,
)


def _snapshot() -> LOBSnapshot:
    return LOBSnapshot(
        timestamp=100,
        bid_prices=(99.99, 99.98, 99.97, 99.96, 99.95),
        ask_prices=(100.01, 100.02, 100.03, 100.04, 100.05),
        bid_sizes=(8_000, 9_000, 10_000, 11_000, 12_000),
        ask_sizes=(7_500, 8_500, 9_500, 10_500, 11_500),
    )


def test_baseline_comparison_returns_foundation_and_static_models() -> None:
    rows = compare_foundation_model_to_baselines(
        generator=ConditionalTrajectoryGenerator(base_volatility_bps=0.0),
        snapshot=_snapshot(),
        recent_events=[],
        instruction=TradeInstruction(side="buy", quantity=20_000, horizon_steps=6),
        num_paths=10,
        seed=1,
    )

    models = {row["model"] for row in rows}

    assert models == {
        "foundation_simulation",
        "static_twap_proxy",
        "visible_book_walk_proxy",
        "almgren_chriss_style_proxy",
    }
    assert all(row["expected_cost_bps"] > 0 for row in rows)


def test_visible_book_walk_cost_increases_with_order_size() -> None:
    small = visible_book_walk_proxy(
        _snapshot(),
        TradeInstruction(side="buy", quantity=5_000, horizon_steps=1),
    )
    large = visible_book_walk_proxy(
        _snapshot(),
        TradeInstruction(side="buy", quantity=40_000, horizon_steps=1),
    )

    assert large["expected_cost_bps"] > small["expected_cost_bps"]


def test_rows_to_markdown_table_formats_report_ready_output() -> None:
    rows = [
        {
            "model": "foundation_simulation",
            "expected_cost_bps": 12.345,
            "p95_cost_bps": 18.765,
            "expected_min_liquidity_score": 0.678,
            "assumption": "Path-dependent.",
        }
    ]

    table = rows_to_markdown_table(rows)

    assert "| model | expected_cost_bps |" in table
    assert "12.35" in table
    assert "foundation_simulation" in table

