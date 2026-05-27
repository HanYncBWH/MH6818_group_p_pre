from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from market_sim_execution import (  # noqa: E402
    ConditionalTrajectoryGenerator,
    TradeInstruction,
    build_stress_scenarios,
    rows_to_markdown_table,
    run_stress_scenario_analysis,
)


def main() -> None:
    instruction = TradeInstruction(
        side="buy",
        quantity=20_000,
        horizon_steps=6,
        participation_rate=0.15,
        aggressiveness=0.55,
        strategy="twap",
    )
    rows = run_stress_scenario_analysis(
        generator=ConditionalTrajectoryGenerator(seed=6818),
        scenarios=build_stress_scenarios(),
        instruction=instruction,
        num_paths=250,
        seed=20260527,
    )

    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    json_path = output_dir / "stress_scenarios.json"
    csv_path = output_dir / "stress_scenarios.csv"
    md_path = output_dir / "stress_scenarios.md"

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(
        rows_to_markdown_table(
            rows,
            columns=(
                "scenario",
                "expected_cost_bps",
                "p95_cost_bps",
                "expected_max_spread",
                "expected_min_depth",
                "expected_min_liquidity_score",
                "decision",
                "description",
            ),
        ),
        encoding="utf-8",
    )

    print(f"Wrote {json_path.relative_to(ROOT)}")
    print(f"Wrote {csv_path.relative_to(ROOT)}")
    print(f"Wrote {md_path.relative_to(ROOT)}")
    for row in rows:
        print(
            row["scenario"],
            f"expected_cost_bps={row['expected_cost_bps']:.2f}",
            f"p95_cost_bps={row['p95_cost_bps']:.2f}",
            f"liquidity_score={row['expected_min_liquidity_score']:.2f}",
            f"decision={row['decision']}",
        )


if __name__ == "__main__":
    main()
