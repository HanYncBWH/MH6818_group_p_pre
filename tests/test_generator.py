from market_sim_execution import ConditionalTrajectoryGenerator, LOBSnapshot, TradeInstruction


def _snapshot() -> LOBSnapshot:
    return LOBSnapshot(
        timestamp=100,
        bid_prices=(99.99, 99.98, 99.97, 99.96, 99.95),
        ask_prices=(100.01, 100.02, 100.03, 100.04, 100.05),
        bid_sizes=(6_000, 7_000, 8_000, 9_000, 10_000),
        ask_sizes=(5_800, 6_800, 7_800, 8_800, 9_800),
    )


def test_generator_is_reproducible_with_fixed_seed() -> None:
    generator = ConditionalTrajectoryGenerator(base_volatility_bps=0.5, seed=123)
    instruction = TradeInstruction(side="buy", quantity=10_000, horizon_steps=5)

    first = generator.simulate(_snapshot(), [], instruction, num_paths=3, seed=777)
    second = generator.simulate(_snapshot(), [], instruction, num_paths=3, seed=777)

    assert first == second


def test_buy_and_sell_injections_move_imbalance_in_opposite_directions() -> None:
    generator = ConditionalTrajectoryGenerator(base_volatility_bps=0.0, seed=123)
    buy = TradeInstruction(side="buy", quantity=8_000, horizon_steps=4, aggressiveness=0.6)
    sell = TradeInstruction(side="sell", quantity=8_000, horizon_steps=4, aggressiveness=0.6)

    buy_path = generator.simulate(_snapshot(), [], buy, num_paths=1, seed=1)[0]
    sell_path = generator.simulate(_snapshot(), [], sell, num_paths=1, seed=1)[0]

    assert buy_path[-1].order_imbalance > sell_path[-1].order_imbalance
    assert buy_path[-1].mid_price > 100.0
    assert sell_path[-1].mid_price < 100.0


def test_execution_schedule_preserves_parent_quantity() -> None:
    instruction = TradeInstruction(side="buy", quantity=12_345, horizon_steps=7, strategy="front_loaded")

    schedule = ConditionalTrajectoryGenerator._execution_schedule(instruction)

    assert len(schedule) == 7
    assert round(sum(schedule), 8) == 12_345
    assert schedule[0] > schedule[-1]

