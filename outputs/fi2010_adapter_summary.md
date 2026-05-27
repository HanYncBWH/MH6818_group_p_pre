# FI-2010 Adapter Demo Result

This output validates the FI-2010 adapter used by the Person 2 prototype.

## Data Source

- Source type: `local_fi2010_zip_member`
- Source path: `data\fi2010_raw\BenchmarkDatasets.zip!BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_7.txt`
- Original matrix shape: `[149, 10000]`
- Interpreted sample shape: `[10000, 149]`
- Orientation: `features_as_rows`

## Feature Summary

- Samples loaded: `10000`
- Total FI-2010 features loaded: `144`
- LOB features used by prototype: `40`
- Label columns: `5`
- Mean relative spread: `20.4558 bps`
- Mean total depth: `20.00`
- Mean order imbalance: `0.000000`
- Realized volatility proxy: `109.0371 bps`
- Last-horizon label distribution: `{'1': 4281, '2': 2182, '3': 3537}`

## Leakage-Safe Window Construction

- Lookback: `10`
- Horizon: `5`
- Snapshots used: `10000`
- Training windows produced: `9986`

## Interpretation

The adapter successfully converts FI-2010-format LOB rows into the same market-state feature structure used by the Person 2 simulator. FI-2010 does not contain explicit order add/cancel/trade messages, so this loader supports LOB-state modelling and leakage-safe sequence construction rather than full order-level market impact replay.