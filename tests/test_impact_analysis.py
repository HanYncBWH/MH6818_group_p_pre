from market_sim_execution import (
    ConditionalTrajectoryGenerator,
    LOBSnapshot,
    TradeInstruction,
    compare_scenarios,
    run_what_if_analysis,
)


def _snapshot() -> LOBSnapshot:
    return LOBSnapshot(
        timestamp=100,
        bid_prices=(99.99, 99.98, 99.97, 99.96, 99.95),
        ask_prices=(100.01, 100.02, 100.03, 100.04, 100.05),
        bid_sizes=(8_000, 9_000, 10_000, 11_000, 12_000),
        ask_sizes=(7_500, 8_500, 9_500, 10_500, 11_500),
    )


def test_larger_order_has_higher_expected_shortfall_when_noise_is_disabled() -> None:
    generator = ConditionalTrajectoryGenerator(base_volatility_bps=0.0, seed=456)
    small = TradeInstruction(side="buy", quantity=5_000, horizon_steps=5, aggressiveness=0.4)
    large = TradeInstruction(side="buy", quantity=20_000, horizon_steps=5, aggressiveness=0.4)

    small_result = run_what_if_analysis(generator, _snapshot(), [], small, num_paths=25, seed=99)
    large_result = run_what_if_analysis(generator, _snapshot(), [], large, num_paths=25, seed=99)

    assert large_result["summary"]["expected_cost_bps"] > small_result["summary"]["expected_cost_bps"]
    assert large_result["summary"]["expected_min_liquidity_score"] < small_result["summary"]["expected_min_liquidity_score"]


def test_more_aggressive_execution_costs_more_than_slow_execution() -> None:
    generator = ConditionalTrajectoryGenerator(base_volatility_bps=0.0, seed=456)
    slow = TradeInstruction(
        side="buy",
        quantity=15_000,
        horizon_steps=8,
        aggressiveness=0.2,
        strategy="back_loaded",
    )
    fast = TradeInstruction(
        side="buy",
        quantity=15_000,
        horizon_steps=4,
        aggressiveness=0.9,
        strategy="front_loaded",
    )

    slow_result, fast_result = compare_scenarios(
        generator,
        _snapshot(),
        [],
        [slow, fast],
        num_paths=25,
        seed=111,
    )

    assert fast_result["summary"]["expected_cost_bps"] > slow_result["summary"]["expected_cost_bps"]
    assert fast_result["summary"]["decision"]["action"] in {"slow_down", "defer_or_split"}


def test_analysis_returns_sample_path_and_decision_guidance() -> None:
    generator = ConditionalTrajectoryGenerator(base_volatility_bps=0.0, seed=456)
    instruction = TradeInstruction(side="sell", quantity=10_000, horizon_steps=5)

    result = run_what_if_analysis(generator, _snapshot(), [], instruction, num_paths=10, seed=12)

    assert result["instruction"]["side"] == "sell"
    assert len(result["sample_path"]) == 5
    assert "expected_cost_bps" in result["summary"]
    assert result["summary"]["decision"]["action"] in {
        "proceed_with_controls",
        "slow_down",
        "defer_or_split",
    }

