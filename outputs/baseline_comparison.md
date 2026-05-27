| model | expected_cost_bps | p95_cost_bps | expected_min_liquidity_score | assumption |
| --- | --- | --- | --- | --- |
| foundation_simulation | 27.05 | 30.52 | 0.71 | Path-dependent conditional trajectory simulation with user-order injection. |
| static_twap_proxy | 4.81 | 5.22 | 0.58 | Static spread/depth cost proxy with no path-dependent liquidity feedback. |
| visible_book_walk_proxy | 1.82 | 1.82 | 1.00 | Immediate visible-depth sweep; ignores hidden liquidity and replenishment. |
| almgren_chriss_style_proxy | 6.03 | 6.64 | 0.90 | Static impact-risk trade-off; does not simulate order-flow feedback. |
