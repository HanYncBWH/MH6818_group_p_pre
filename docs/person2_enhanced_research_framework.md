# Person 2 Enhanced Research Framework

## Purpose

This document upgrades the Person 2 contribution from a system description into a research-style model design. It can be used to strengthen Section 3 of the final report and to explain why the proposed architecture is scientifically coherent, empirically testable and practically relevant for investment-banking trade execution.

## 1. Research Positioning

### 1.1 Core Research Question

The central research question for Person 2 is:

```text
Can a conditional market simulation foundation model learn market microstructure dynamics
from sequential LOB and order-flow data, and use a hypothetical user order to generate
decision-relevant future market trajectories for trade execution?
```

This question is deliberately different from a standard price-prediction task. The project does not ask only whether the next mid-price will move up or down. It asks whether a model can simulate the market response to an execution decision.

### 1.2 Sub-Research Questions

The model design can be organised around four sub-questions:

| Research Question | Person 2 Design Response |
| --- | --- |
| RQ1: How should high-frequency market states be represented? | Use a hybrid representation combining LOB snapshots, order events, trades, cancellations and derived microstructure features. |
| RQ2: How can a model learn market dynamics rather than only price direction? | Train the model to generate future order-flow and LOB-state trajectories, not only next-price labels. |
| RQ3: How can a trader's hypothetical order be incorporated? | Encode the parent order and execution schedule as control tokens for conditional trajectory generation. |
| RQ4: How can simulated paths support execution decisions? | Translate generated trajectories into implementation shortfall, p95 cost, spread widening, depth depletion and liquidity-risk metrics. |

### 1.3 Research Hypothesis

The proposed model is based on the following hypothesis:

```text
H1: A conditional generative model trained on sequential market microstructure data can
produce richer execution-decision signals than static price or cost models because it
captures path-dependent liquidity, order-flow response and market-impact uncertainty.
```

The prototype does not prove this hypothesis at production scale. Instead, it demonstrates that the modelling workflow is feasible, leakage-safe and economically interpretable.

## 2. Formal Problem Formulation

### 2.1 Unit of Analysis

The unit of analysis is a decision timestamp `t` for one instrument. At that timestamp, the trading desk observes the market state and considers submitting a hypothetical parent order.

The model receives:

```text
X_t = historical market context up to time t
u_t = user execution control at time t
R = market rules and matching constraints
```

where:

- `X_t` contains recent LOB states, order events, trades, cancellations and derived features.
- `u_t` contains side, quantity, horizon, aggressiveness, participation rate and schedule.
- `R` contains market rules such as tick size, no negative depth and matching logic.

The model outputs:

```text
Y_{t+1:t+H}^{(1:N)} ~ P_theta(Y | X_t, u_t, R)
```

where each `Y` is one simulated future market trajectory.

### 2.2 Counterfactual Impact Definition

Application 2 uses the model counterfactually:

```text
Baseline path:  Y_base ~ P_theta(Y | X_t, u_t = no trade, R)
Injected path:  Y_inj  ~ P_theta(Y | X_t, u_t = proposed trade, R)
Market impact:  Delta(Y) = Y_inj - Y_base
```

This is not a claim of perfect causal identification. It is a controlled simulation framework that helps traders reason about the incremental effect of their own order under the model's learned market dynamics.

### 2.3 Target Outputs

For trade execution, raw trajectories must be converted into economic variables:

| Output | Interpretation |
| --- | --- |
| Expected implementation shortfall | Average execution cost relative to arrival price. |
| p95 implementation shortfall | Tail-cost estimate for risk-aware execution. |
| Maximum spread widening | Liquidity stress caused or encountered during execution. |
| Minimum depth | Worst visible liquidity state during the simulated horizon. |
| Liquidity score | Normalised measure of remaining execution capacity. |
| Decision signal | Proceed, slow down, split order, or defer execution. |

## 3. Model Architecture Rationale

### 3.1 Why a Market State Encoder?

The Market State Encoder is needed because raw LOB and order-flow data are high-dimensional, irregular and path-dependent. A single snapshot is insufficient. The same spread and depth can imply different execution risk depending on whether the book is replenishing, being cancelled, or being aggressively consumed.

The encoder therefore compresses recent market history into a latent market regime:

```text
z_t = Encoder(X_t)
```

This latent state should capture:

- Liquidity level.
- Order-flow pressure.
- Volatility regime.
- Spread regime.
- Cancellation intensity.
- Depth resilience.
- Intraday trading condition.

### 3.2 Why a Conditional Trajectory Generator?

A point forecast cannot answer the execution question because trading risk is distributional. The desk needs a range of possible future states, especially tail outcomes. Therefore the generator is conditional and stochastic:

```text
Y_{t+1:t+H}^{(n)} = Generator(z_t, u_t, epsilon_n)
```

where `epsilon_n` represents path uncertainty. This allows the system to generate many plausible paths and estimate expected cost, p95 cost and worst-case cost.

### 3.3 Why a Market Rule Layer?

Generative models can create statistically plausible but mechanically invalid states. The market rule layer prevents invalid outputs:

- Negative depth.
- Crossed books after matching.
- Fills without executable liquidity.
- Price levels that violate tick size.
- Impossible execution prices.

This layer gives the model financial credibility. It turns a generic sequence generator into a market simulation engine.

### 3.4 Why Hybrid Order-Level and State-Level Modelling?

Order-level data explain the mechanism of market change, while state-level LOB frames summarise the current tradable environment. A professional model should use both:

| Representation | Strength | Limitation |
| --- | --- | --- |
| Order-level events | Captures add/cancel/trade mechanisms and market impact channels. | Very long sequences and high compute cost. |
| LOB state frames | Compact view of spread, depth and imbalance. | May hide the event mechanism behind state changes. |
| Hybrid representation | Balances mechanism and scalability. | Requires careful alignment and leakage-safe feature construction. |

## 4. Data-to-Model Schema

### 4.1 Input Feature Families

| Feature Family | Examples | Research Role |
| --- | --- | --- |
| Price ladder | Bid/ask prices across levels | Spatial structure of market liquidity. |
| Size ladder | Bid/ask sizes across levels | Visible execution capacity. |
| Spread features | Absolute and relative spread | Transaction cost and liquidity tightness. |
| Depth features | Bid depth, ask depth, total depth | Execution capacity and depletion risk. |
| Imbalance features | Full-book and top-book imbalance | Directional pressure and adverse selection. |
| Order-flow features | Signed trade flow, add/cancel intensity | Mechanism of short-term market movement. |
| Volatility features | Recent realised volatility | Tail-risk and uncertainty conditioning. |
| User controls | Side, size, horizon, aggressiveness | Counterfactual execution scenario. |

### 4.2 Leakage-Safe Construction

The model input must obey the information set at decision time:

```text
Input features at t:       information <= t
Target trajectory labels:  information > t
```

This is essential because high-frequency market data are strongly autocorrelated. Random row-level splitting or accidental future-feature joins would overstate model performance.

## 5. Training Design

### 5.1 Stage 1: Self-Supervised Market Pretraining

Objective: learn general market microstructure dynamics.

Possible tasks:

- Predict next event type.
- Predict next side.
- Predict price level or distance from best quote.
- Predict size bucket.
- Reconstruct masked LOB levels.
- Predict short-horizon spread/depth/imbalance.

### 5.2 Stage 2: Trajectory Rollout Training

Objective: make generated paths stable over multiple future steps.

The model should not only be accurate one step ahead. It must remain plausible when rolled forward. Scheduled sampling or rollout-based losses can reduce compounding error.

### 5.3 Stage 3: Execution-Conditioned Fine-Tuning

Objective: teach the model how large institutional orders interact with liquidity.

Training examples should include:

- Market state before execution.
- Parent order side and size.
- Child order schedule.
- Realised fills.
- Execution prices.
- Post-trade market response.

### 5.4 Stage 4: Calibration and Stress Conditioning

Objective: make uncertainty estimates useful.

Calibration should check whether p50/p90/p95 simulated outcomes match realised market outcomes across:

- Normal liquidity.
- Thin-book periods.
- High-volatility periods.
- Opening and closing windows.
- Strong order-imbalance regimes.

## 6. Objective Function Design

The full objective can be written as:

```text
L = L_event + lambda_1 L_state + lambda_2 L_rollout
    + lambda_3 L_impact + lambda_4 L_validity + lambda_5 L_calibration
```

| Loss Component | Purpose |
| --- | --- |
| `L_event` | Learn order-event dynamics. |
| `L_state` | Predict LOB state variables such as spread, depth and imbalance. |
| `L_rollout` | Keep multi-step generated trajectories realistic. |
| `L_impact` | Align predicted execution cost with realised internal execution outcomes. |
| `L_validity` | Penalise impossible market states. |
| `L_calibration` | Improve distributional reliability and tail-risk estimates. |

This objective is research-oriented because it evaluates whether the model learns the market as a dynamic system, not only whether it predicts a single label.

## 7. Evaluation Logic Owned by Person 2

Person 2 should evaluate whether the model design supports Application 2. This is narrower than Person 3's full trajectory reliability and anomaly-detection work.

### 7.1 Person 2 Evaluation Questions

| Evaluation Question | Current Prototype Evidence |
| --- | --- |
| Does the data pipeline avoid look-ahead leakage? | Unit tests validate leakage-safe sequence construction. |
| Does larger order size increase projected cost? | Impact tests confirm monotonic cost under controlled conditions. |
| Does aggressive execution increase cost? | What-if scenario output shows front-loaded execution has higher cost. |
| Does thin liquidity produce higher risk? | Stress output shows thin-book cost and liquidity deterioration. |
| Does the model produce actionable decision signals? | Output maps scenarios to slow down or defer/split actions. |

### 7.2 Boundary with Person 3

Person 3 should extend this into full model evaluation and anomaly detection:

- Statistical realism of simulated trajectories.
- Calibration of generated path distributions.
- Detection of abnormal spread, depth, volatility, imbalance or cancellation ratio.
- Anomaly score and compliance alert logic.
- Manipulation-detection prototype.

Person 2 should mention this boundary clearly to avoid overlap.

## 8. Ablation and Sensitivity Plan

A professional research design should include ablation logic even if the full production model is not trained.

| Ablation | Research Purpose |
| --- | --- |
| Remove order-flow features | Test whether trades/cancellations improve impact estimates beyond LOB snapshots. |
| Remove user control tokens | Test whether the model can distinguish execution strategies. |
| Remove market rule layer | Test whether rule constraints reduce invalid trajectories. |
| Compare static baseline vs trajectory simulator | Test value of path-dependent simulation. |
| Compare normal vs stress regimes | Test whether the model responds to liquidity and volatility conditions. |

The current prototype implements a small part of this plan through baseline comparison and stress scenario outputs.

## 9. Prototype Mapping

The current proof-of-concept is intentionally simplified. It does not train a production LMM, but it maps each research component to a testable proxy.

| Full Research Component | Prototype Implementation |
| --- | --- |
| Market state representation | `features.py` builds spread, depth, imbalance, flow and volatility features. |
| Conditional trajectory generation | `generator.py` simulates path-dependent market response to injected orders. |
| Impact analysis | `impact.py` reports expected cost, p95 cost, spread/depth/liquidity metrics. |
| Baseline comparison | `baselines.py` compares static TWAP, visible book-walk and AC-style proxies. |
| Stress evaluation | `scenarios.py` evaluates normal, thin-book, high-volatility and imbalance regimes. |
| Report-ready visualisation | `run_visualizations.py` generates PNG/SVG figures. |
| Automated validation | `tests/` verifies leakage safety, monotonicity, reproducibility and scenario behavior. |

## 10. Professional Limitations

The report should be explicit about limitations:

- The prototype is not a trained foundation model.
- The generated paths are calibrated proxies, not learned from full exchange-level data.
- The baseline comparison demonstrates design logic, not production accuracy.
- Counterfactual impact is difficult to verify because only one market path is observed.
- Real deployment would require licensed order-level data, internal execution records, matching-engine validation and trader governance.

These limitations strengthen the report because they show research discipline rather than overclaiming.

## 11. Suggested Final Report Paragraph

The Person 2 contribution can be summarised as follows:

> We formulate trade execution as a conditional market-simulation problem rather than a point price-prediction problem. At each decision timestamp, the model observes a leakage-safe sequence of LOB states, order-flow events, trades, cancellations and microstructure features. A Market State Encoder converts this context into a latent liquidity and order-flow regime. A Conditional Trajectory Generator then injects the trader's hypothetical parent order and generates a distribution of future market trajectories under market-rule constraints. The resulting paths are translated into implementation shortfall, p95 tail cost, spread widening, depth depletion and liquidity-score metrics. This design allows the execution desk to compare order size, speed, horizon and strategy before placing the trade. The prototype operationalises this logic through a simplified simulator, baseline comparison and stress-scenario tests, while a production implementation would require exchange-level order data, internal execution records and full trajectory calibration.

