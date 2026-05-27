# Person 2 - Model Architecture and Training Approach

## 3. Model Architecture and Training Approach

### 3.0 Research Design Overview

Person 2 frames the project as a conditional market-simulation research problem. The model is not designed as a conventional supervised classifier that predicts only the next mid-price direction. Instead, it estimates a conditional distribution of future market trajectories:

```text
Y_{t+1:t+H}^{(1:N)} ~ P_theta(Y | X_t, u_t, R)
```

where `X_t` is the leakage-safe market context available at decision time, `u_t` is the trader's hypothetical execution instruction and `R` represents market rules such as tick size, queue consistency and matching logic. The research hypothesis is that a trajectory-generating model can provide richer execution decision support than static impact formulas because it captures path-dependent liquidity, order-flow response and uncertainty.

The detailed research framing, ablation logic and prototype mapping are provided in `docs/person2_enhanced_research_framework.md`.

### 3.1 Model Architecture

#### 3.1.1 Research Positioning

The proposed system is a **Market Simulation Foundation Model for Investment Banking Trade Execution Decision Support**. Its objective is not simply to predict the next price movement. Instead, it learns a conditional market dynamics model: given the current limit order book (LOB), recent order flow, trades, cancellations, volatility, spread, depth, imbalance, market rules and a user-injected execution order, the model generates plausible future market trajectories.

This follows the research logic of MarS/LMM: financial markets can be treated as a high-resolution virtual environment in which orders, rather than prices alone, are the primitive events. In our project boundary, we do not reproduce the full MarS engine. We borrow the core idea of an order-level generative market model and adapt it to a narrower investment-banking use case: execution decision support for large institutional orders.

The proposed model is therefore a conditional generative world model for market microstructure. It supports questions such as:

- What is likely to happen to price, spread, visible depth and liquidity if a desk submits a large buy or sell order now?
- How does the outcome change if the order is split into smaller child orders?
- Is the current market state suitable for aggressive execution, or should the desk wait for liquidity replenishment?
- What range of implementation shortfall should the trader expect under normal, thin-book or stressed conditions?

#### 3.1.2 System-Level Architecture

The proposed architecture has five layers:

1. **Market Data Ingestion and Reconstruction Layer**  
   This layer receives historical or real-time LOB/order-flow data. In production, the assumed data sources are licensed exchange-level order book feeds and anonymised internal execution records from OMS/EMS systems. The layer reconstructs market-by-order or market-by-price states, aligns timestamps, removes corrupted events and enforces exchange rules such as tick size, session boundaries and price-time priority.

2. **Sequential Market Representation Layer**  
   Raw market messages are converted into model inputs. The model receives both event-level tokens and state-level frames:
   - Event tokens: order add, cancel, modify, trade, fill and user-injected execution order.
   - LOB state frames: bid/ask prices and sizes across multiple levels.
   - Derived microstructure features: spread, relative spread, depth, order imbalance, microprice, signed trade flow, cancellation intensity and realised volatility.
   - Control variables: order side, parent order size, urgency, target participation rate, execution horizon and proposed execution style.

3. **Market State Encoder**  
   The Market State Encoder maps recent market history into a latent representation of the current market regime. It should combine:
   - Price-level embeddings to capture the spatial structure of bid/ask ladders.
   - Event-type embeddings to distinguish add, cancel and trade events.
   - Time-delta embeddings to handle irregular high-frequency timestamps.
   - Instrument and session embeddings to separate liquidity regimes across stocks and intraday periods.
   - A temporal Transformer or sequence model to represent path dependence in order flow.

   The encoder output is a compact market-state vector containing information about liquidity, volatility, imbalance, order-flow pressure and market resiliency.

4. **Conditional Trajectory Generator**  
   The Conditional Trajectory Generator uses the encoded market state and user control tokens to generate future market trajectories. It can be designed as an autoregressive order generator, an order-batch generator, or a hybrid of both:
   - The order-level generator produces fine-grained add/cancel/trade events.
   - The batch-level generator produces short-horizon distributions of aggregate order flow and LOB states.
   - A conditioning module injects the user's hypothetical parent order and controls the scenario.

   The output is not a single deterministic forecast. It is a distribution of future paths, allowing the desk to evaluate expected cost, tail cost and uncertainty.

5. **Market Rule and Clearing-House Consistency Layer**  
   Generated orders are passed through a simulated matching engine. This layer ensures that generated trajectories respect market mechanics:
   - No negative queue sizes.
   - No crossed book after matching.
   - Price levels follow tick-size constraints.
   - Executions occur only when buy and sell prices cross.
   - User-injected orders are matched consistently with available liquidity.

   This layer is essential because a generative model can produce statistically plausible but mechanically invalid states unless constrained by exchange rules.

#### 3.1.3 Model Inputs

At each decision time `t`, the model receives a context window:

```text
X_t = {
  LOB_{t-L:t},
  order_events_{t-L:t},
  trades_{t-L:t},
  cancellations_{t-L:t},
  spread_{t-L:t},
  depth_{t-L:t},
  volatility_{t-L:t},
  imbalance_{t-L:t},
  market_rules,
  user_order_control
}
```

The user order control is the key feature for Application 2:

```text
u_t = {
  side: buy/sell,
  parent_order_size,
  target_horizon,
  child_order_schedule,
  aggressiveness,
  participation_rate,
  execution_style
}
```

This design allows the same foundation model to answer multiple downstream tasks. Without user injection, it can forecast market states. With user injection, it becomes a what-if simulation engine.

#### 3.1.4 Model Outputs

The model generates `N` simulated future trajectories:

```text
Y_{t:t+H}^{(n)} = {
  generated_order_events,
  simulated_LOB_states,
  mid_price_path,
  spread_path,
  depth_path,
  liquidity_path,
  fills_and_execution_prices,
  implementation_shortfall
}
```

For execution decision support, the raw paths are transformed into economic diagnostics:

- Expected implementation shortfall.
- 50th/95th percentile execution cost.
- Maximum spread widening.
- Minimum available depth.
- Liquidity recovery speed.
- Probability of exceeding a desk-defined cost threshold.
- Recommendation: proceed, slow down, split order, or wait.

### 3.2 Training Objective and Process

#### 3.2.1 Training Objective

The full model should be trained using a multi-objective loss. A single next-price loss would be too narrow because the system must reproduce realistic market microstructure dynamics.

The proposed training objective is:

```text
L = L_event + lambda_1 L_state + lambda_2 L_trajectory
    + lambda_3 L_impact + lambda_4 L_validity + lambda_5 L_calibration
```

where:

- `L_event`: autoregressive likelihood loss for next order event or next order batch.
- `L_state`: reconstruction/prediction loss for spread, depth, mid-price, microprice, volatility and imbalance.
- `L_trajectory`: multi-step forecasting loss over future LOB states and order-flow paths.
- `L_impact`: supervised or counterfactual loss using internal execution records, measuring predicted versus realised implementation shortfall, fill rate and post-trade market response.
- `L_validity`: penalty for invalid generated market states, such as negative depth or crossed books.
- `L_calibration`: distributional calibration loss ensuring that simulated path uncertainty matches observed historical variation.

This objective explicitly aligns the model with the project goal: simulating future market trajectories and translating them into execution decisions.

#### 3.2.2 Training Stages

The proposed training process has four stages.

**Stage 1: Self-Supervised Market Dynamics Pretraining**

The model is first trained on large-scale historical order-level data. The goal is to learn general market microstructure dynamics, including order arrivals, cancellations, trades, spread changes and depth replenishment. The model learns from sequences rather than labels manually created by analysts.

Pretraining tasks include:

- Predict next order event type.
- Predict next order side and size bucket.
- Predict next price level or relative price distance from the best quote.
- Predict next short-horizon LOB state.
- Reconstruct masked order events or masked LOB levels.

**Stage 2: Trajectory-Level Generative Training**

The model is then trained to generate multi-step market paths. Teacher forcing can be used at early stages, followed by scheduled sampling so that the model learns to recover from its own generated states. This is important because what-if analysis requires stable rollouts over multiple future steps.

**Stage 3: Execution-Conditioned Fine-Tuning**

If anonymised internal execution records are available, the model is fine-tuned on historical parent orders and realised execution outcomes. Each training example contains:

- Market state at decision time.
- Actual parent order instruction.
- Child order schedule.
- Realised fills, execution prices and shortfall.
- Post-execution market trajectory.

This stage teaches the model how institutional execution interacts with liquidity and market impact.

**Stage 4: Scenario and Stress Calibration**

The model is calibrated against known market regimes:

- Normal liquidity.
- Thin book.
- High volatility.
- Opening and closing auction-adjacent windows.
- News-driven or stress periods.

The purpose is not only to minimise average error but also to produce credible tail scenarios for risk-aware decision support.

### 3.3 How Sequential Market Data Is Fed Into the Model

#### 3.3.1 Training Window Construction

The model uses rolling windows. For each decision timestamp `t`:

```text
Context window:  [t-L, ..., t]
Prediction path: [t+1, ..., t+H]
```

Only information available at or before `t` can appear in the context. This prevents look-ahead bias. Future trades, future cancellations and future price movements are labels or target trajectories, not input features.

In practical terms:

1. Reconstruct the LOB from raw order messages.
2. Align trades, cancellations and quote updates by timestamp.
3. Generate derived features at each snapshot.
4. Build rolling context windows.
5. Pair each context window with the future realised trajectory.
6. Split train/validation/test by date, not by random row, to avoid leakage across adjacent high-frequency observations.

#### 3.3.2 Feature Representation

For each time step, the state vector contains:

- Best bid and ask.
- Prices and sizes across top `K` LOB levels.
- Mid-price and microprice.
- Absolute and relative spread.
- Bid depth, ask depth and total depth.
- Top-of-book and full-book imbalance.
- Signed trade flow.
- Signed cancellation flow.
- Cancellation-to-add ratio.
- Realised volatility over the recent window.
- Intraday time bucket and session indicator.

Event-level data can be represented as discrete tokens:

```text
[event_type, side, price_level, size_bucket, time_delta_bucket, participant_type]
```

This hybrid representation is important. Pure LOB snapshots may miss the mechanism behind state changes, while pure event tokens may make it harder to preserve macro-level liquidity information.

#### 3.3.3 User Order Injection During Training and Inference

For Application 2, the model must support counterfactual orders. The user order is encoded as a control token and inserted into the trajectory generator. During training, historical internal execution orders provide observed examples. During inference, a trader can specify a hypothetical order that may not have occurred historically.

The generator then simulates two families of paths:

- **Baseline path:** what the market may do without the user order.
- **Injected path:** what the market may do after including the user order.

The difference between the two is the model-implied market impact:

```text
Impact = Simulated_Injected_Path - Simulated_Baseline_Path
```

This counterfactual comparison is more useful for execution than a raw price forecast because it isolates the incremental effect of the desk's own action.

### 3.4 Scalability and Infrastructure Assumptions

#### 3.4.1 Data Infrastructure

A production system would require a high-frequency data lake and stream processing pipeline:

- Licensed exchange-level order book data with nanosecond or microsecond timestamps.
- Internal OMS/EMS execution records, anonymised and access controlled.
- Reconstructed order book states stored in partitioned intraday files.
- Feature store with leakage-safe as-of joins.
- Data quality checks for missing packets, crossed books, abnormal timestamps and corporate actions.

The prototype can use FI-2010 or simplified LOB-style data only to demonstrate input preparation and evaluation logic. It does not represent a production-grade training corpus.

#### 3.4.2 Compute Assumptions

The full model is computationally heavy because order-level sequences are long and irregular. A plausible production setup includes:

- Distributed GPU training for pretraining.
- Mixed precision training.
- Sequence packing and efficient attention for long order-flow contexts.
- Model parallelism or sharded training for large parameter counts.
- Offline nightly retraining or periodic fine-tuning.
- Low-latency inference service for intraday scenario generation.

For trading-desk usage, inference must be much faster than training. The desk does not need a new model per query; it needs fast conditional rollouts from a trained model.

#### 3.4.3 Governance and Deployment Assumptions

The system is a decision-support tool, not an autonomous trading engine. Recommended governance controls include:

- Human trader approval before execution.
- Confidence intervals and tail-risk metrics shown with every recommendation.
- Monitoring of realised versus simulated shortfall.
- Regime drift detection.
- Kill-switch if the model produces invalid market states or unstable recommendations.
- Restricted access to internal execution data.

### 3.5 Link to Person 3 Evaluation Framework

Person 3 can evaluate whether simulated trajectories are realistic and useful. The proposed evaluation dimensions are:

- **Statistical realism:** distribution of returns, spreads, depths, order imbalance and event intensities.
- **Microstructure validity:** no negative depth, no impossible crossed book, realistic queue depletion and replenishment.
- **Forecast quality:** multi-step error for price, spread, depth and volatility.
- **Impact accuracy:** predicted versus realised implementation shortfall on historical execution records.
- **Decision usefulness:** whether the model improves execution cost, slippage control or risk avoidance relative to baseline heuristics.

This connects the architecture to the empirical demonstration: even if the prototype is simplified, it can test whether the modeling workflow is coherent, leakage-safe and economically interpretable.

## References Used for This Section

- Li, J. et al. (2025). *MarS: A Financial Market Simulation Engine Powered by Generative Foundation Model*. ICLR 2025. https://openreview.net/pdf/b6faae768b8f1de961ac54f667a981cde8ceaa3b.pdf
- Ntakaris, A. et al. (2017/2020). *Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods*. https://arxiv.org/abs/1705.03233
- Databento. *Nasdaq TotalView-ITCH / XNAS.ITCH documentation*. https://databento.com/docs/venues-and-datasets/xnas-itch
- Zhang, Z., Zohren, S., Roberts, S. (2018/2019). *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*. https://arxiv.org/abs/1808.03668
- Cont, R., Kukanov, A., Stoikov, S. (2014). *The Price Impact of Order Book Events*. https://arxiv.org/abs/1011.6402
- Almgren, R., Chriss, N. (2000/2001). *Optimal Execution of Portfolio Transactions*. https://doi.org/10.21314/JOR.2001.041
