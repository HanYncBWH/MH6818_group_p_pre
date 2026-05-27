from __future__ import annotations

from typing import Iterable, List, Mapping, Optional, Sequence

from .features import compute_microstructure_features
from .generator import ConditionalTrajectoryGenerator
from .impact import run_what_if_analysis
from .types import LOBSnapshot, OrderEvent, TradeInstruction


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator else default


def _half_spread_bps(snapshot: LOBSnapshot) -> float:
    return _safe_div(snapshot.spread / 2.0, snapshot.mid_price) * 10_000.0


def static_twap_cost_proxy(
    snapshot: LOBSnapshot,
    recent_events: Iterable[OrderEvent],
    instruction: TradeInstruction,
) -> Mapping[str, float | str]:
    """Simple participation-cost baseline using only static depth and spread."""

    features = compute_microstructure_features(snapshot, recent_events)
    opposite_depth = (
        float(features["ask_depth"]) if instruction.side == "buy" else float(features["bid_depth"])
    )
    child_qty = instruction.quantity / instruction.horizon_steps
    participation_pressure = _safe_div(child_qty, max(opposite_depth, 1.0))
    urgency_multiplier = max(1.0, (8.0 / instruction.horizon_steps) ** 0.5)
    volatility_buffer = max(1.0, float(features["realized_volatility_bps"])) * 0.25
    expected_cost_bps = (
        _half_spread_bps(snapshot)
        + 7.5 * participation_pressure**0.5 * (1.0 + instruction.aggressiveness) * urgency_multiplier
        + volatility_buffer
    )
    return {
        "model": "static_twap_proxy",
        "expected_cost_bps": expected_cost_bps,
        "p95_cost_bps": expected_cost_bps + 1.65 * volatility_buffer,
        "expected_min_liquidity_score": max(0.05, 1.0 - participation_pressure * instruction.horizon_steps),
        "assumption": "Static spread/depth cost proxy with no path-dependent liquidity feedback.",
    }


def visible_book_walk_proxy(
    snapshot: LOBSnapshot,
    instruction: TradeInstruction,
) -> Mapping[str, float | str]:
    """Immediate execution baseline that walks visible LOB levels."""

    if instruction.side == "buy":
        prices = snapshot.ask_prices
        sizes = snapshot.ask_sizes
        direction = 1.0
    else:
        prices = snapshot.bid_prices
        sizes = snapshot.bid_sizes
        direction = -1.0

    remaining = instruction.quantity
    notional = 0.0
    visible_qty = sum(sizes)
    tick = abs(prices[1] - prices[0]) if len(prices) > 1 else max(snapshot.spread, 0.01)

    for price, size in zip(prices, sizes):
        fill = min(remaining, size)
        notional += fill * price
        remaining -= fill
        if remaining <= 0:
            break

    if remaining > 0:
        depth_shortfall = _safe_div(remaining, max(visible_qty, 1.0))
        extrapolated_price = prices[-1] + direction * tick * (1.0 + 10.0 * depth_shortfall)
        notional += remaining * extrapolated_price

    execution_price = notional / instruction.quantity
    if instruction.side == "buy":
        expected_cost_bps = (execution_price - snapshot.mid_price) / snapshot.mid_price * 10_000.0
    else:
        expected_cost_bps = (snapshot.mid_price - execution_price) / snapshot.mid_price * 10_000.0
    expected_cost_bps = max(expected_cost_bps, _half_spread_bps(snapshot))
    visible_coverage = min(1.0, _safe_div(visible_qty, instruction.quantity))

    return {
        "model": "visible_book_walk_proxy",
        "expected_cost_bps": expected_cost_bps,
        "p95_cost_bps": expected_cost_bps,
        "expected_min_liquidity_score": visible_coverage,
        "assumption": "Immediate visible-depth sweep; ignores hidden liquidity and replenishment.",
    }


def almgren_chriss_style_proxy(
    snapshot: LOBSnapshot,
    recent_events: Iterable[OrderEvent],
    instruction: TradeInstruction,
    risk_aversion: float = 0.15,
) -> Mapping[str, float | str]:
    """Static optimal-execution-style baseline with temporary impact and volatility risk."""

    features = compute_microstructure_features(snapshot, recent_events)
    total_depth = max(float(features["total_depth"]), 1.0)
    volatility_bps = max(1.0, float(features["realized_volatility_bps"]))
    participation = min(instruction.quantity / total_depth, 5.0)
    trading_rate = instruction.quantity / instruction.horizon_steps
    rate_pressure = trading_rate / total_depth

    temporary_impact = 10.0 * rate_pressure**0.5 * (1.0 + instruction.aggressiveness)
    permanent_impact = 4.0 * participation**0.5
    risk_term = risk_aversion * volatility_bps * instruction.horizon_steps**0.5
    expected_cost_bps = _half_spread_bps(snapshot) + temporary_impact + permanent_impact + risk_term

    return {
        "model": "almgren_chriss_style_proxy",
        "expected_cost_bps": expected_cost_bps,
        "p95_cost_bps": expected_cost_bps + 1.65 * risk_term,
        "expected_min_liquidity_score": max(0.05, 1.0 - min(0.95, participation * 0.5)),
        "assumption": "Static impact-risk trade-off; does not simulate order-flow feedback.",
    }


def compare_foundation_model_to_baselines(
    generator: ConditionalTrajectoryGenerator,
    snapshot: LOBSnapshot,
    recent_events: Iterable[OrderEvent],
    instruction: TradeInstruction,
    num_paths: int = 250,
    seed: int = 6818,
) -> List[Mapping[str, float | str]]:
    """Return comparable rows for the simulator and simple execution baselines."""

    cached_events = list(recent_events)
    simulation = run_what_if_analysis(
        generator=generator,
        snapshot=snapshot,
        recent_events=cached_events,
        instruction=instruction,
        num_paths=num_paths,
        seed=seed,
    )
    summary = simulation["summary"]
    rows: List[Mapping[str, float | str]] = [
        {
            "model": "foundation_simulation",
            "expected_cost_bps": float(summary["expected_cost_bps"]),
            "p95_cost_bps": float(summary["p95_cost_bps"]),
            "expected_min_liquidity_score": float(summary["expected_min_liquidity_score"]),
            "assumption": "Path-dependent conditional trajectory simulation with user-order injection.",
        },
        static_twap_cost_proxy(snapshot, cached_events, instruction),
        visible_book_walk_proxy(snapshot, instruction),
        almgren_chriss_style_proxy(snapshot, cached_events, instruction),
    ]
    return rows


def rows_to_markdown_table(
    rows: Sequence[Mapping[str, float | str]],
    columns: Optional[Sequence[str]] = None,
) -> str:
    if columns is None:
        columns = (
            "model",
            "expected_cost_bps",
            "p95_cost_bps",
            "expected_min_liquidity_score",
            "assumption",
        )
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        cells = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                cells.append(f"{value:.2f}")
            else:
                cells.append(str(value))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *body]) + "\n"

