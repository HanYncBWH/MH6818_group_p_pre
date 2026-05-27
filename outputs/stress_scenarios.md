| scenario | expected_cost_bps | p95_cost_bps | expected_max_spread | expected_min_depth | expected_min_liquidity_score | decision | description |
| --- | --- | --- | --- | --- | --- | --- | --- |
| normal_liquidity | 27.44 | 31.33 | 0.02 | 85053.38 | 0.71 | slow_down | Balanced order book with moderate recent flow. |
| thin_book | 82.78 | 86.99 | 0.35 | 14688.82 | 0.07 | defer_or_split | Visible depth is materially lower and spread is wider. |
| high_volatility | 26.92 | 160.03 | 0.04 | 85053.38 | 0.71 | defer_or_split | Recent trades show unstable short-horizon price moves. |
| buy_side_pressure | 70.67 | 75.87 | 0.18 | 72340.82 | 0.15 | defer_or_split | Strong bid depth and thin ask depth before a buy order. |
| sell_side_pressure | 23.19 | 27.85 | 0.03 | 70053.38 | 0.74 | slow_down | Thin bid depth and heavier ask depth, indicating sell-side pressure. |
