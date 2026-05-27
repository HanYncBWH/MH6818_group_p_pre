from __future__ import annotations

from statistics import mean
from typing import Iterable, List, Mapping, Sequence

from .generator import ConditionalTrajectoryGenerator
from .types import LOBSnapshot, MarketTrajectoryPoint, OrderEvent, TradeInstruction


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _weighted_cost(path: Sequence[MarketTrajectoryPoint]) -> float:
    total_qty = sum(point.executed_qty for point in path)
    if total_qty == 0:
        return 0.0
    return sum(point.implementation_shortfall_bps * point.executed_qty for point in path) / total_qty


def summarize_trajectories(
    trajectories: Sequence[Sequence[MarketTrajectoryPoint]],
) -> Mapping[str, float]:
    """Aggregate path-level market impact, liquidity and cost diagnostics."""

    if not trajectories:
        raise ValueError("trajectories must not be empty")
    path_costs = [_weighted_cost(path) for path in trajectories]
    final_mid_prices = [path[-1].mid_price for path in trajectories]
    max_spreads = [max(point.spread for point in path) for path in trajectories]
    min_depths = [min(point.total_depth for point in path) for path in trajectories]
    min_liquidity_scores = [min(point.liquidity_score for point in path) for path in trajectories]
    final_imbalances = [path[-1].order_imbalance for path in trajectories]

    return {
        "expected_cost_bps": mean(path_costs),
        "median_cost_bps": _percentile(path_costs, 0.50),
        "p95_cost_bps": _percentile(path_costs, 0.95),
        "worst_cost_bps": max(path_costs),
        "expected_final_mid_price": mean(final_mid_prices),
        "expected_max_spread": mean(max_spreads),
        "expected_min_depth": mean(min_depths),
        "expected_min_liquidity_score": mean(min_liquidity_scores),
        "expected_final_order_imbalance": mean(final_imbalances),
        "path_count": float(len(trajectories)),
    }


def _decision_guidance(summary: Mapping[str, float], instruction: TradeInstruction) -> Mapping[str, str]:
    expected_cost = summary["expected_cost_bps"]
    p95_cost = summary["p95_cost_bps"]
    liquidity_score = summary["expected_min_liquidity_score"]

    if p95_cost > 35 or liquidity_score < 0.45:
        action = "defer_or_split"
        explanation = (
            "Projected tail cost or liquidity depletion is high; split the parent order, "
            "use a longer window, or wait for book replenishment."
        )
    elif expected_cost > 18 or instruction.aggressiveness > 0.75:
        action = "slow_down"
        explanation = (
            "Execution is feasible but expensive; reduce aggressiveness and prefer passive "
            "or participation-capped child orders."
        )
    else:
        action = "proceed_with_controls"
        explanation = (
            "Projected impact is within the model's operating band; proceed with real-time "
            "monitoring of spread, depth and shortfall."
        )
    return {"action": action, "explanation": explanation}


def run_what_if_analysis(
    generator: ConditionalTrajectoryGenerator,
    snapshot: LOBSnapshot,
    recent_events: Iterable[OrderEvent],
    instruction: TradeInstruction,
    num_paths: int = 200,
    seed: int = 6818,
) -> Mapping[str, object]:
    trajectories = generator.simulate(
        snapshot=snapshot,
        recent_events=recent_events,
        instruction=instruction,
        num_paths=num_paths,
        seed=seed,
    )
    summary = dict(summarize_trajectories(trajectories))
    summary["decision"] = _decision_guidance(summary, instruction)
    return {
        "instruction": {
            "side": instruction.side,
            "quantity": instruction.quantity,
            "horizon_steps": instruction.horizon_steps,
            "participation_rate": instruction.participation_rate,
            "aggressiveness": instruction.aggressiveness,
            "strategy": instruction.strategy,
        },
        "summary": summary,
        "sample_path": [point.__dict__ for point in trajectories[0]],
    }


def compare_scenarios(
    generator: ConditionalTrajectoryGenerator,
    snapshot: LOBSnapshot,
    recent_events: Iterable[OrderEvent],
    instructions: Sequence[TradeInstruction],
    num_paths: int = 200,
    seed: int = 6818,
) -> List[Mapping[str, object]]:
    results: List[Mapping[str, object]] = []
    cached_events = list(recent_events)
    for index, instruction in enumerate(instructions, start=1):
        analysis = run_what_if_analysis(
            generator=generator,
            snapshot=snapshot,
            recent_events=cached_events,
            instruction=instruction,
            num_paths=num_paths,
            seed=seed + index * 10_000,
        )
        results.append({"scenario_id": f"scenario_{index}", **analysis})
    return results

