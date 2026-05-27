from __future__ import annotations

import math
import random
from typing import Iterable, List, Optional, Sequence

from .features import compute_microstructure_features
from .types import LOBSnapshot, MarketTrajectoryPoint, OrderEvent, TradeInstruction


class ConditionalTrajectoryGenerator:
    """Small, testable proxy for the report's proposed Conditional Trajectory Generator.

    A production system would replace this calibrated stochastic proxy with a trained
    order-level foundation model. The interface is intentionally close to that target:
    current market state + past order flow + user-injected order -> future trajectories.
    """

    def __init__(
        self,
        impact_scale_bps: float = 9.0,
        resilience: float = 0.35,
        liquidity_recovery: float = 0.18,
        base_volatility_bps: float = 1.5,
        seed: int = 6818,
    ) -> None:
        if impact_scale_bps < 0:
            raise ValueError("impact_scale_bps must be non-negative")
        if not 0 <= resilience <= 1:
            raise ValueError("resilience must be in [0, 1]")
        if not 0 <= liquidity_recovery <= 1:
            raise ValueError("liquidity_recovery must be in [0, 1]")
        if base_volatility_bps < 0:
            raise ValueError("base_volatility_bps must be non-negative")
        self.impact_scale_bps = impact_scale_bps
        self.resilience = resilience
        self.liquidity_recovery = liquidity_recovery
        self.base_volatility_bps = base_volatility_bps
        self.seed = seed

    def simulate(
        self,
        snapshot: LOBSnapshot,
        recent_events: Iterable[OrderEvent],
        instruction: TradeInstruction,
        num_paths: int = 100,
        seed: Optional[int] = None,
    ) -> List[List[MarketTrajectoryPoint]]:
        if num_paths <= 0:
            raise ValueError("num_paths must be positive")

        features = compute_microstructure_features(snapshot, recent_events)
        arrival_mid = snapshot.mid_price
        initial_spread = snapshot.spread
        initial_bid_depth = float(features["bid_depth"])
        initial_ask_depth = float(features["ask_depth"])
        initial_total_depth = max(initial_bid_depth + initial_ask_depth, 1.0)
        feature_volatility = float(features["realized_volatility_bps"])
        volatility_bps = max(self.base_volatility_bps, feature_volatility)
        direction = 1 if instruction.side == "buy" else -1
        schedule = self._execution_schedule(instruction)
        horizon_pressure = math.sqrt(max(1.0, 8.0 / instruction.horizon_steps))

        trajectories: List[List[MarketTrajectoryPoint]] = []
        for path_index in range(num_paths):
            path_seed = (self.seed if seed is None else seed) + path_index
            rng = random.Random(path_seed)
            mid_price = arrival_mid
            spread = initial_spread
            bid_depth = initial_bid_depth
            ask_depth = initial_ask_depth
            persistent_impact_bps = 0.0
            path: List[MarketTrajectoryPoint] = []

            for step, child_qty in enumerate(schedule, start=1):
                opposite_depth = ask_depth if instruction.side == "buy" else bid_depth
                participation = min(child_qty / max(opposite_depth, 1.0), 4.0)
                temporary_impact_bps = (
                    direction
                    * self.impact_scale_bps
                    * math.sqrt(max(participation, 0.0))
                    * (1.0 + instruction.aggressiveness)
                    * horizon_pressure
                )
                persistent_impact_bps = (
                    persistent_impact_bps * (1.0 - self.resilience)
                    + temporary_impact_bps * 0.35
                )

                imbalance = (bid_depth - ask_depth) / max(bid_depth + ask_depth, 1.0)
                noise_bps = rng.gauss(0.0, volatility_bps * math.sqrt(1.0 + abs(imbalance)))
                mid_move_bps = temporary_impact_bps + persistent_impact_bps + noise_bps
                mid_price = max(0.01, mid_price * (1.0 + mid_move_bps / 10_000.0))

                spread_widening = min(0.85, participation * 0.35 * (1.0 + instruction.aggressiveness))
                spread = spread * (1.0 + spread_widening)
                spread = initial_spread + (spread - initial_spread) * (1.0 - self.resilience * 0.25)

                depletion = child_qty * (1.0 + 0.5 * instruction.aggressiveness)
                if instruction.side == "buy":
                    ask_depth = max(1.0, ask_depth - depletion)
                    ask_depth += (initial_ask_depth - ask_depth) * self.liquidity_recovery
                    bid_depth += (initial_bid_depth - bid_depth) * self.liquidity_recovery
                else:
                    bid_depth = max(1.0, bid_depth - depletion)
                    bid_depth += (initial_bid_depth - bid_depth) * self.liquidity_recovery
                    ask_depth += (initial_ask_depth - ask_depth) * self.liquidity_recovery

                total_depth = max(bid_depth + ask_depth, 1.0)
                order_imbalance = (bid_depth - ask_depth) / total_depth
                execution_price = (
                    mid_price
                    + direction * spread * 0.5 * (1.0 + 0.4 * instruction.aggressiveness)
                    + direction * abs(temporary_impact_bps) * arrival_mid / 10_000.0 * 0.25
                )
                if instruction.side == "buy":
                    shortfall_bps = (execution_price - arrival_mid) / arrival_mid * 10_000.0
                else:
                    shortfall_bps = (arrival_mid - execution_price) / arrival_mid * 10_000.0

                liquidity_score = min(1.5, total_depth / initial_total_depth) * min(
                    1.5, initial_spread / max(spread, 1e-9)
                )

                path.append(
                    MarketTrajectoryPoint(
                        step=step,
                        mid_price=mid_price,
                        spread=spread,
                        total_depth=total_depth,
                        order_imbalance=order_imbalance,
                        realized_volatility_bps=volatility_bps,
                        executed_qty=child_qty,
                        execution_price=execution_price,
                        implementation_shortfall_bps=shortfall_bps,
                        liquidity_score=liquidity_score,
                    )
                )
            trajectories.append(path)
        return trajectories

    @staticmethod
    def _execution_schedule(instruction: TradeInstruction) -> Sequence[float]:
        horizon = instruction.horizon_steps
        if instruction.strategy == "twap":
            weights = [1.0] * horizon
        elif instruction.strategy == "front_loaded":
            weights = [float(horizon - index) for index in range(horizon)]
        else:
            weights = [float(index + 1) for index in range(horizon)]

        if instruction.aggressiveness:
            weights = [
                weight * (1.0 + instruction.aggressiveness * (horizon - index) / horizon)
                for index, weight in enumerate(weights)
            ]
        total_weight = sum(weights)
        return [instruction.quantity * weight / total_weight for weight in weights]
