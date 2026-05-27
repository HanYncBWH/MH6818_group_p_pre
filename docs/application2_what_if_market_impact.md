# Person 2 - Application 2: What-if Market Impact Analysis

## 5.2 Application 2: What-if Market Impact Analysis

### 5.2.1 Business Problem

In investment banking trade execution, a desk often needs to execute a large parent order under liquidity and market impact constraints. A simple price forecast does not answer the most important execution question: **What will our own order do to the market?**

For example, a trader may need to buy a large equity position for an institutional client. The desk must decide:

- Whether to trade immediately or wait.
- How large each child order should be.
- Whether to use aggressive marketable orders or more passive limit orders.
- Which trading window has enough liquidity.
- How much implementation shortfall and tail cost should be expected.

Application 2 addresses this problem by using the proposed Market Simulation Foundation Model as a counterfactual simulation engine.

### 5.2.2 Model Use

The user inputs a hypothetical execution instruction:

```text
Large order:
  side = buy or sell
  parent order size = Q
  execution horizon = H
  target participation rate = POV
  aggressiveness = low/medium/high
  execution style = TWAP / VWAP-like / front-loaded / back-loaded / passive
```

The model conditions on:

- Current LOB state.
- Recent order flow.
- Recent trades and cancellations.
- Spread and depth.
- Volatility.
- Order imbalance.
- Intraday liquidity regime.
- Market rules.

It then generates many possible future trajectories with the user order injected into the market. The output is a distribution, not one forecast.

### 5.2.3 Analytical Workflow

The proposed workflow has six steps:

1. **Market State Encoding**  
   The current LOB and recent order flow are encoded by the Market State Encoder. The encoder identifies whether the market is deep, thin, balanced, one-sided, volatile or resilient.

2. **User Order Injection**  
   The trader's hypothetical order is converted into control tokens. For example, a large buy order with high urgency is represented differently from a slow passive buy program.

3. **Trajectory Generation**  
   The Conditional Trajectory Generator simulates multiple future paths. Each path contains generated order events, spread, depth, mid-price, liquidity and fills.

4. **Market Rule Matching**  
   The simulated clearing-house layer matches generated orders and the user's injected child orders under market rules.

5. **Impact Measurement**  
   The system compares the injected scenario to a baseline scenario without the user order. The difference is interpreted as counterfactual market impact.

6. **Decision Translation**  
   Results are translated into execution guidance: proceed, slow down, split the order, change the trading window or wait for liquidity.

### 5.2.4 Output Metrics

The output dashboard should report:

- Expected implementation shortfall in basis points.
- Median and 95th percentile execution cost.
- Worst simulated cost.
- Expected spread widening.
- Expected minimum visible depth.
- Probability of liquidity score falling below a threshold.
- Expected fill quality and execution price.
- Post-trade price impact.
- Recovery speed of the order book.

These metrics directly support execution decisions. For example, a high 95th percentile cost indicates tail-risk even if the average cost looks acceptable.

### 5.2.5 Economic Decision Translation

The model output maps to execution actions:

| Simulation Finding | Execution Decision |
| --- | --- |
| Low expected cost and stable depth | Proceed with planned execution |
| Moderate expected cost but high uncertainty | Use smaller child orders and monitor |
| High spread widening | Reduce aggressiveness or wait |
| Severe depth depletion | Split order across longer horizon |
| Strong one-sided imbalance against the trade | Delay or use passive execution |
| High p95 shortfall | Require trader review before execution |
| Fast liquidity recovery | Use patient schedule |
| Slow liquidity recovery | Avoid concentrated execution |

This is the main business value of the application: it converts simulated market microstructure into practical execution choices.

### 5.2.6 Example Scenario

Suppose the desk wants to buy 20,000 shares. The model evaluates three strategies:

1. **Slow back-loaded execution:** lower urgency, longer horizon.
2. **Balanced TWAP execution:** medium urgency, medium horizon.
3. **Aggressive front-loaded execution:** high urgency, short horizon.

The model is expected to show that aggressive execution has higher shortfall, larger spread widening and stronger depth depletion. The recommendation may therefore be to slow down or split the order unless urgency dominates cost control.

This example is implemented in `scripts/run_what_if_demo.py`, which produces scenario summaries in `outputs/what_if_demo_summary.json`.

In the latest prototype run, the same 20,000-share buy order produced the following pattern:

| Scenario | Horizon | Aggressiveness | Expected Cost | p95 Cost | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Back-loaded | 10 | 0.25 | 26.69 bps | 32.14 bps | slow_down |
| TWAP | 6 | 0.55 | 27.45 bps | 31.40 bps | slow_down |
| Front-loaded | 3 | 0.90 | 33.40 bps | 36.23 bps | defer_or_split |

The result is directionally consistent with the intended business logic: higher urgency and more front-loaded execution increase the expected cost and make the recommendation more conservative.

### 5.2.6.1 Baseline and Stress-Test Support

Additional empirical support is provided in `docs/baseline_and_stress_results.md`. The baseline comparison contrasts the proposed path-dependent foundation simulation against static TWAP, visible book-walk and Almgren-Chriss-style cost proxies. The stress scenario output evaluates the same parent order under normal liquidity, thin-book, high-volatility and order-imbalance conditions.

These outputs strengthen the research argument because Application 2 is not evaluated only under one normal case. It is tested against alternative execution assumptions and stressed market regimes, which is closer to how an investment-banking execution desk would assess model usefulness.

### 5.2.7 Evaluation Metrics for Application 2

Application 2 should be evaluated with both statistical and economic metrics:

- **Impact prediction error:** difference between predicted and realised implementation shortfall.
- **Cost ranking accuracy:** whether the model correctly ranks alternative execution strategies by realised cost.
- **Calibration:** whether observed costs fall within predicted confidence intervals.
- **Tail-risk recall:** whether the model identifies high-cost execution windows.
- **Decision uplift:** improvement versus baseline TWAP/VWAP or static Almgren-Chriss style assumptions.
- **Robustness:** performance across liquidity regimes, volatility regimes and intraday time buckets.

### 5.2.8 Risks and Limitations

The application has important limitations:

- Counterfactual market impact cannot be perfectly verified because only one real execution path is observed.
- Internal execution records may be biased toward the bank's own historical strategies.
- A model trained on normal market periods may understate stress-period impact.
- Generated trajectories may look plausible statistically but still fail exchange-level validity unless constrained by a matching engine.
- The system should support human decision-making rather than automatically execute trades.

### 5.2.9 Final Position

Application 2 is the clearest example of why a market simulation foundation model is more useful than a traditional price predictor for investment banking execution. The value is not only forecasting where the price may move. The value is estimating how the desk's own trading action changes liquidity, execution cost and market risk before the trade is placed.
