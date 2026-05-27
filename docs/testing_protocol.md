# Testing Protocol for the Person 2 System

## 1. Purpose

The testing objective is to verify that the proposed market simulation foundation model is:

- Data-leakage safe.
- Microstructure-aware.
- Mechanically valid.
- Economically interpretable.
- Useful for what-if execution decision support.

The included Python tests validate the prototype interface. A full production model would require additional backtesting, calibration and governance tests.

## 2. Automated Prototype Tests

Run:

```powershell
python -m pytest
```

The included tests cover:

- **Feature construction:** LOB, spread, depth, imbalance, trade flow and cancellation features are computed correctly.
- **Data leakage prevention:** future events are excluded from the model context at each decision timestamp.
- **Training window construction:** context windows and future target windows are separated.
- **Generator reproducibility:** fixed seeds produce identical simulated trajectories.
- **Directional validity:** buy and sell injections move imbalance and mid-price in opposite directions when noise is disabled.
- **Execution schedule validity:** child order schedules sum to the parent order size.
- **Counterfactual monotonicity:** larger orders produce higher expected shortfall and more liquidity depletion.
- **Aggressiveness sensitivity:** faster, more aggressive schedules cost more than slower schedules under identical market conditions.
- **Decision output completeness:** what-if analysis returns scenario metrics and execution guidance.

## 3. Full-System Testing for the Proposed Foundation Model

### 3.1 Data Quality Tests

- Validate timestamp ordering and remove duplicate or out-of-order packets.
- Check that bid prices are below ask prices after reconstruction.
- Check non-negative depth at every level.
- Detect crossed books, locked books and abnormal spread spikes.
- Verify tick-size compliance.
- Reconcile trades with order book updates when message data permits.
- Confirm train/validation/test splits are date-based.

### 3.2 Leakage Tests

- All features must be computed using only information available at decision time.
- Normalisation parameters must be fitted only on training data.
- Future realised execution prices must never be included in model inputs.
- Labels and target trajectories must begin strictly after the context window.

### 3.3 Statistical Realism Tests

Compare simulated and historical distributions for:

- Mid-price returns.
- Spread.
- Bid/ask depth.
- Order imbalance.
- Trade arrival intensity.
- Cancellation intensity.
- Volatility clustering.
- Intraday seasonality.

Useful metrics include KS distance, Wasserstein distance, autocorrelation error and moment error.

### 3.4 Market-Mechanics Validity Tests

- No negative queue sizes.
- No impossible fills.
- No generated execution without crossing or matching.
- No invalid price level relative to tick size.
- LOB state remains internally consistent after generated events.

### 3.5 Counterfactual Impact Tests

For historical execution records:

- Replay the market state at the parent order start time.
- Inject the actual parent order into the simulator.
- Compare predicted fills, execution cost and post-trade price response against realised outcomes.
- Repeat across order sizes, liquidity regimes and volatility regimes.

Key metrics:

- MAE/RMSE of implementation shortfall.
- Directional accuracy of impact.
- Rank correlation across alternative execution schedules.
- Calibration of p50/p90/p95 cost forecasts.

### 3.6 Stress Tests

- Thin-book regime.
- High-volatility regime.
- One-sided order imbalance.
- Opening and closing windows.
- Sudden liquidity withdrawal.
- Large child order relative to visible depth.

The model should not simply output a point forecast; it should widen uncertainty and raise decision warnings under stressed conditions.

### 3.7 Human-in-the-Loop Acceptance Tests

For desk deployment:

- Does the system explain which variables drive the recommendation?
- Does the trader see expected and tail cost?
- Does the system show uncertainty rather than false precision?
- Does it allow the trader to compare multiple schedules?
- Does it log all recommendations and realised outcomes for model monitoring?

## 4. Prototype Demo Test

Run:

```powershell
python scripts/run_what_if_demo.py
```

The demo compares slow, balanced and aggressive execution schedules for the same parent order. Expected behaviour:

- Aggressive execution should have higher expected shortfall.
- Aggressive execution should have worse tail cost.
- Liquidity score should fall as execution pressure rises.
- Decision guidance should become more conservative as cost and liquidity risk increase.

## 5. Baseline and Stress Scenario Tests

Run:

```powershell
python scripts/run_baseline_comparison.py
python scripts/run_stress_scenarios.py
```

The baseline comparison checks whether the foundation-model-style simulator provides richer, path-dependent diagnostics than static execution-cost proxies. The stress scenario script checks whether the what-if system responds sensibly when liquidity, volatility and order-book imbalance change.

Expected behaviour:

- Static baselines should produce simple point estimates with limited path information.
- Thin-book conditions should increase expected execution cost and reduce liquidity score.
- High-volatility conditions should increase tail cost.
- Buy-side pressure with thin ask depth should be expensive for a large buy order.
- Decision guidance should become more conservative in stressed regimes.

## 6. Interpretation

The prototype tests do not prove that a production LMM is accurate. They verify that the system design is coherent, leakage-safe and economically meaningful. For the final report, this is sufficient to support the claim that the proposed architecture can be operationalised and evaluated in a disciplined research framework.
