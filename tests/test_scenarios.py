from market_sim_execution import (
    ConditionalTrajectoryGenerator,
    TradeInstruction,
    build_stress_scenarios,
    run_stress_scenario_analysis,
)


def test_build_stress_scenarios_returns_named_unique_scenarios() -> None:
    scenarios = build_stress_scenarios()
    names = [scenario.scenario for scenario in scenarios]

    assert len(scenarios) >= 5
    assert len(names) == len(set(names))
    assert "thin_book" in names
    assert "high_volatility" in names


def test_thin_book_has_worse_cost_and_liquidity_than_normal() -> None:
    rows = run_stress_scenario_analysis(
        generator=ConditionalTrajectoryGenerator(base_volatility_bps=0.0),
        scenarios=build_stress_scenarios(),
        instruction=TradeInstruction(side="buy", quantity=20_000, horizon_steps=6),
        num_paths=20,
        seed=5,
    )
    by_name = {row["scenario"]: row for row in rows}

    assert by_name["thin_book"]["expected_cost_bps"] > by_name["normal_liquidity"]["expected_cost_bps"]
    assert (
        by_name["thin_book"]["expected_min_liquidity_score"]
        < by_name["normal_liquidity"]["expected_min_liquidity_score"]
    )
    assert by_name["thin_book"]["decision"] in {"slow_down", "defer_or_split"}

