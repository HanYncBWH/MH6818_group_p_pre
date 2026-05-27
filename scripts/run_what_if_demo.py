from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from market_sim_execution import (
    ConditionalTrajectoryGenerator,
    LOBSnapshot,
    OrderEvent,
    TradeInstruction,
    compare_scenarios,
)


def main() -> None:
    snapshot = LOBSnapshot(
        timestamp=1_000_000,
        bid_prices=(99.99, 99.98, 99.97, 99.96, 99.95),
        ask_prices=(100.01, 100.02, 100.03, 100.04, 100.05),
        bid_sizes=(8_000, 9_500, 10_000, 11_000, 12_000),
        ask_sizes=(7_500, 8_500, 9_500, 10_500, 11_500),
        last_trade_price=100.0,
    )
    recent_events = [
        OrderEvent(timestamp=999_900, event_type="trade", side="buy", size=800, price=100.01),
        OrderEvent(timestamp=999_930, event_type="cancel", side="sell", size=350, price=100.02),
        OrderEvent(timestamp=999_960, event_type="add", side="sell", size=600, price=100.03),
        OrderEvent(timestamp=999_980, event_type="trade", side="sell", size=450, price=99.99),
    ]
    instructions = [
        TradeInstruction(
            side="buy",
            quantity=20_000,
            horizon_steps=10,
            participation_rate=0.08,
            aggressiveness=0.25,
            strategy="back_loaded",
        ),
        TradeInstruction(
            side="buy",
            quantity=20_000,
            horizon_steps=6,
            participation_rate=0.15,
            aggressiveness=0.55,
            strategy="twap",
        ),
        TradeInstruction(
            side="buy",
            quantity=20_000,
            horizon_steps=3,
            participation_rate=0.30,
            aggressiveness=0.90,
            strategy="front_loaded",
        ),
    ]

    generator = ConditionalTrajectoryGenerator(seed=6818)
    results = compare_scenarios(
        generator=generator,
        snapshot=snapshot,
        recent_events=recent_events,
        instructions=instructions,
        num_paths=250,
        seed=20260527,
    )

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "what_if_demo_summary.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Wrote {output_path}")
    for result in results:
        summary = result["summary"]
        instruction = result["instruction"]
        print(
            result["scenario_id"],
            instruction["strategy"],
            f"horizon={instruction['horizon_steps']}",
            f"aggr={instruction['aggressiveness']}",
            f"expected_cost_bps={summary['expected_cost_bps']:.2f}",
            f"p95_cost_bps={summary['p95_cost_bps']:.2f}",
            f"decision={summary['decision']['action']}",
        )


if __name__ == "__main__":
    main()
