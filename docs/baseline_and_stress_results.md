# Baseline Comparison and Stress Scenario Results

This document provides empirical support for Person 2's model design and Application 2. The results come from the executable research prototype and are intended as a proof-of-concept rather than a production trading model.

## 1. Baseline Comparison

The same 20,000-share buy order is evaluated using the proposed foundation-model-style simulator and three traditional baselines.

| model | expected_cost_bps | p95_cost_bps | expected_min_liquidity_score | assumption |
| --- | --- | --- | --- | --- |
| foundation_simulation | 27.05 | 30.52 | 0.71 | Path-dependent conditional trajectory simulation with user-order injection. |
| static_twap_proxy | 4.81 | 5.22 | 0.58 | Static spread/depth cost proxy with no path-dependent liquidity feedback. |
| visible_book_walk_proxy | 1.82 | 1.82 | 1.00 | Immediate visible-depth sweep; ignores hidden liquidity and replenishment. |
| almgren_chriss_style_proxy | 6.03 | 6.64 | 0.90 | Static impact-risk trade-off; does not simulate order-flow feedback. |

### Interpretation

The static baselines produce lower cost estimates because they do not simulate path-dependent liquidity feedback, future order-flow response, spread widening or uncertainty in generated market trajectories. This is exactly the limitation that the proposed foundation model is designed to address. The foundation simulation is more conservative because it explicitly rolls forward market states after the user order is injected.

This comparison should not be interpreted as proving that the prototype is more accurate than the baselines. Rather, it demonstrates the research value of the proposed design: the model can produce distributional, path-aware execution diagnostics, while traditional baselines mostly produce static cost approximations.

## 2. Stress Scenario Output

The same 20,000-share buy order is evaluated under different market regimes.

| scenario | expected_cost_bps | p95_cost_bps | expected_max_spread | expected_min_depth | expected_min_liquidity_score | decision | description |
| --- | --- | --- | --- | --- | --- | --- | --- |
| normal_liquidity | 27.44 | 31.33 | 0.02 | 85053.38 | 0.71 | slow_down | Balanced order book with moderate recent flow. |
| thin_book | 82.78 | 86.99 | 0.35 | 14688.82 | 0.07 | defer_or_split | Visible depth is materially lower and spread is wider. |
| high_volatility | 26.92 | 160.03 | 0.04 | 85053.38 | 0.71 | defer_or_split | Recent trades show unstable short-horizon price moves. |
| buy_side_pressure | 70.67 | 75.87 | 0.18 | 72340.82 | 0.15 | defer_or_split | Strong bid depth and thin ask depth before a buy order. |
| sell_side_pressure | 23.19 | 27.85 | 0.03 | 70053.38 | 0.74 | slow_down | Thin bid depth and heavier ask depth, indicating sell-side pressure. |

### Interpretation

The stress output behaves consistently with market microstructure intuition:

- Thin-book conditions materially increase expected cost and reduce the liquidity score.
- High-volatility conditions produce a large p95 cost even when expected cost remains close to normal, which supports risk-aware decision-making.
- Buy-side pressure with thin ask liquidity creates high cost for a buy order.
- Sell-side pressure is less expensive for a buy order because more ask-side liquidity is available, although the desk should still monitor adverse price drift.

## 3. Report-Ready Claim

These outputs support the final report's core argument: a market simulation foundation model can provide richer execution decision support than static execution-cost formulas because it generates path-level scenarios, captures liquidity deterioration and reports tail-risk metrics. This aligns with the investment-banking use case where traders need to decide not only whether an order is executable, but how execution speed, order size and market regime interact.

