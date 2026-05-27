from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Mapping, Sequence

from .generator import ConditionalTrajectoryGenerator
from .impact import run_what_if_analysis
from .types import LOBSnapshot, OrderEvent, TradeInstruction


@dataclass(frozen=True)
class StressScenario:
    scenario: str
    description: str
    snapshot: LOBSnapshot
    recent_events: Sequence[OrderEvent]


def _snapshot(
    timestamp: int = 1_000_000,
    spread: float = 0.02,
    bid_sizes: Sequence[float] = (8_000, 9_500, 10_000, 11_000, 12_000),
    ask_sizes: Sequence[float] = (7_500, 8_500, 9_500, 10_500, 11_500),
) -> LOBSnapshot:
    mid = 100.0
    half = spread / 2.0
    tick = 0.01
    bid_prices = tuple(mid - half - tick * index for index in range(len(bid_sizes)))
    ask_prices = tuple(mid + half + tick * index for index in range(len(ask_sizes)))
    return LOBSnapshot(
        timestamp=timestamp,
        bid_prices=bid_prices,
        ask_prices=ask_prices,
        bid_sizes=bid_sizes,
        ask_sizes=ask_sizes,
        last_trade_price=mid,
    )


def build_stress_scenarios() -> List[StressScenario]:
    normal_events = [
        OrderEvent(timestamp=999_900, event_type="trade", side="buy", size=800, price=100.01),
        OrderEvent(timestamp=999_930, event_type="cancel", side="sell", size=350, price=100.02),
        OrderEvent(timestamp=999_960, event_type="add", side="sell", size=600, price=100.03),
        OrderEvent(timestamp=999_980, event_type="trade", side="sell", size=450, price=99.99),
    ]
    high_vol_events = [
        OrderEvent(timestamp=999_850, event_type="trade", side="buy", size=900, price=100.30),
        OrderEvent(timestamp=999_890, event_type="trade", side="sell", size=1_100, price=99.72),
        OrderEvent(timestamp=999_930, event_type="trade", side="buy", size=1_300, price=100.24),
        OrderEvent(timestamp=999_960, event_type="cancel", side="sell", size=1_400, price=100.04),
        OrderEvent(timestamp=999_985, event_type="trade", side="sell", size=1_000, price=99.78),
    ]
    return [
        StressScenario(
            scenario="normal_liquidity",
            description="Balanced order book with moderate recent flow.",
            snapshot=_snapshot(),
            recent_events=normal_events,
        ),
        StressScenario(
            scenario="thin_book",
            description="Visible depth is materially lower and spread is wider.",
            snapshot=_snapshot(
                spread=0.04,
                bid_sizes=(2_000, 2_300, 2_500, 2_800, 3_000),
                ask_sizes=(1_800, 2_100, 2_300, 2_600, 2_800),
            ),
            recent_events=normal_events,
        ),
        StressScenario(
            scenario="high_volatility",
            description="Recent trades show unstable short-horizon price moves.",
            snapshot=_snapshot(spread=0.03),
            recent_events=high_vol_events,
        ),
        StressScenario(
            scenario="buy_side_pressure",
            description="Strong bid depth and thin ask depth before a buy order.",
            snapshot=_snapshot(
                spread=0.03,
                bid_sizes=(12_000, 13_000, 14_000, 15_000, 16_000),
                ask_sizes=(2_000, 2_300, 2_600, 2_900, 3_200),
            ),
            recent_events=normal_events,
        ),
        StressScenario(
            scenario="sell_side_pressure",
            description="Thin bid depth and heavier ask depth, indicating sell-side pressure.",
            snapshot=_snapshot(
                spread=0.03,
                bid_sizes=(2_000, 2_300, 2_600, 2_900, 3_200),
                ask_sizes=(12_000, 13_000, 14_000, 15_000, 16_000),
            ),
            recent_events=normal_events,
        ),
    ]


def run_stress_scenario_analysis(
    generator: ConditionalTrajectoryGenerator,
    scenarios: Iterable[StressScenario],
    instruction: TradeInstruction,
    num_paths: int = 250,
    seed: int = 6818,
) -> List[Mapping[str, float | str]]:
    rows: List[Mapping[str, float | str]] = []
    for index, scenario in enumerate(scenarios, start=1):
        result = run_what_if_analysis(
            generator=generator,
            snapshot=scenario.snapshot,
            recent_events=scenario.recent_events,
            instruction=instruction,
            num_paths=num_paths,
            seed=seed + index * 10_000,
        )
        summary = result["summary"]
        rows.append(
            {
                "scenario": scenario.scenario,
                "description": scenario.description,
                "expected_cost_bps": float(summary["expected_cost_bps"]),
                "p95_cost_bps": float(summary["p95_cost_bps"]),
                "expected_max_spread": float(summary["expected_max_spread"]),
                "expected_min_depth": float(summary["expected_min_depth"]),
                "expected_min_liquidity_score": float(summary["expected_min_liquidity_score"]),
                "decision": str(summary["decision"]["action"]),
            }
        )
    return rows

