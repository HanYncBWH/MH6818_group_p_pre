from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Tuple

Side = Literal["buy", "sell"]
EventType = Literal["add", "cancel", "trade", "inject"]
Strategy = Literal["twap", "front_loaded", "back_loaded"]


def _as_tuple(values: Sequence[float], name: str) -> Tuple[float, ...]:
    if not values:
        raise ValueError(f"{name} must not be empty")
    converted = tuple(float(value) for value in values)
    if any(value < 0 for value in converted):
        raise ValueError(f"{name} must contain non-negative values")
    return converted


@dataclass(frozen=True)
class LOBSnapshot:
    """Top-of-book and depth snapshot at a decision timestamp."""

    timestamp: int
    bid_prices: Sequence[float]
    ask_prices: Sequence[float]
    bid_sizes: Sequence[float]
    ask_sizes: Sequence[float]
    last_trade_price: Optional[float] = None

    def __post_init__(self) -> None:
        bid_prices = _as_tuple(self.bid_prices, "bid_prices")
        ask_prices = _as_tuple(self.ask_prices, "ask_prices")
        bid_sizes = _as_tuple(self.bid_sizes, "bid_sizes")
        ask_sizes = _as_tuple(self.ask_sizes, "ask_sizes")

        if not (len(bid_prices) == len(ask_prices) == len(bid_sizes) == len(ask_sizes)):
            raise ValueError("bid and ask prices/sizes must have the same depth")
        if any(price <= 0 for price in bid_prices + ask_prices):
            raise ValueError("prices must be positive")
        if bid_prices[0] >= ask_prices[0]:
            raise ValueError("best bid must be lower than best ask")

        object.__setattr__(self, "bid_prices", bid_prices)
        object.__setattr__(self, "ask_prices", ask_prices)
        object.__setattr__(self, "bid_sizes", bid_sizes)
        object.__setattr__(self, "ask_sizes", ask_sizes)

    @property
    def depth_levels(self) -> int:
        return len(self.bid_prices)

    @property
    def best_bid(self) -> float:
        return self.bid_prices[0]

    @property
    def best_ask(self) -> float:
        return self.ask_prices[0]

    @property
    def mid_price(self) -> float:
        return (self.best_bid + self.best_ask) / 2.0

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid


@dataclass(frozen=True)
class OrderEvent:
    """Order-level event used to reconstruct order-flow context."""

    timestamp: int
    event_type: EventType
    side: Side
    size: float
    price: Optional[float] = None
    participant: str = "market"

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("event size must be positive")
        if self.price is not None and self.price <= 0:
            raise ValueError("event price must be positive")
        if self.event_type not in {"add", "cancel", "trade", "inject"}:
            raise ValueError(f"unsupported event_type: {self.event_type}")
        if self.side not in {"buy", "sell"}:
            raise ValueError(f"unsupported side: {self.side}")


@dataclass(frozen=True)
class TradeInstruction:
    """Counterfactual user order injected into the simulator."""

    side: Side
    quantity: float
    horizon_steps: int
    participation_rate: float = 0.1
    aggressiveness: float = 0.5
    strategy: Strategy = "twap"

    def __post_init__(self) -> None:
        if self.side not in {"buy", "sell"}:
            raise ValueError(f"unsupported side: {self.side}")
        if self.quantity <= 0:
            raise ValueError("quantity must be positive")
        if self.horizon_steps <= 0:
            raise ValueError("horizon_steps must be positive")
        if not 0 < self.participation_rate <= 1:
            raise ValueError("participation_rate must be in (0, 1]")
        if not 0 <= self.aggressiveness <= 1:
            raise ValueError("aggressiveness must be in [0, 1]")
        if self.strategy not in {"twap", "front_loaded", "back_loaded"}:
            raise ValueError(f"unsupported strategy: {self.strategy}")


@dataclass(frozen=True)
class MarketTrajectoryPoint:
    """One generated future market state after matching the injected child order."""

    step: int
    mid_price: float
    spread: float
    total_depth: float
    order_imbalance: float
    realized_volatility_bps: float
    executed_qty: float
    execution_price: float
    implementation_shortfall_bps: float
    liquidity_score: float

