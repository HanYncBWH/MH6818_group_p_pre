from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from market_sim_execution import (  # noqa: E402
    ConditionalTrajectoryGenerator,
    LOBSnapshot,
    OrderEvent,
    TradeInstruction,
    compare_foundation_model_to_baselines,
    rows_to_markdown_table,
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
    instruction = TradeInstruction(
        side="buy",
        quantity=20_000,
        horizon_steps=6,
        participation_rate=0.15,
        aggressiveness=0.55,
        strategy="twap",
    )

    rows = compare_foundation_model_to_baselines(
        generator=ConditionalTrajectoryGenerator(seed=6818),
        snapshot=snapshot,
        recent_events=recent_events,
        instruction=instruction,
        num_paths=250,
        seed=20260527,
    )

    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    json_path = output_dir / "baseline_comparison.json"
    csv_path = output_dir / "baseline_comparison.csv"
    md_path = output_dir / "baseline_comparison.md"

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(rows_to_markdown_table(rows), encoding="utf-8")

    print(f"Wrote {json_path.relative_to(ROOT)}")
    print(f"Wrote {csv_path.relative_to(ROOT)}")
    print(f"Wrote {md_path.relative_to(ROOT)}")
    for row in rows:
        print(
            row["model"],
            f"expected_cost_bps={row['expected_cost_bps']:.2f}",
            f"p95_cost_bps={row['p95_cost_bps']:.2f}",
            f"liquidity_score={row['expected_min_liquidity_score']:.2f}",
        )


if __name__ == "__main__":
    main()

