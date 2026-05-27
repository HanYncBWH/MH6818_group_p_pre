# FI-2010 Evaluation and Visualization Results

This result uses the real FI-2010 nested zip file, not synthetic data.

## Dataset Run

- Source: `data\fi2010_raw\BenchmarkDatasets.zip!BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_7.txt`
- Samples evaluated: `10000`
- Original matrix shape: `[149, 10000]`
- Total FI-2010 features loaded: `144`
- LOB features used by snapshot adapter: `40`
- Leakage-safe windows produced: `9986`

## Market-State Diagnostics

- Mean relative spread: `17.6865 bps`
- Realized volatility proxy: `77.1113 bps`
- Last-horizon label distribution: `{'1': 4281, '2': 2182, '3': 3537}`

## Baseline Market-State Classification

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Majority class baseline | 0.3257 | 0.1638 |
| Nearest-centroid baseline | 0.3730 | 0.1811 |

## Figures

- `outputs/figures/fi2010_figure_01_label_distribution.png`
- `outputs/figures/fi2010_figure_02_market_state_diagnostics.png`
- `outputs/figures/fi2010_figure_03_baseline_confusion_matrix.png`
- `outputs/figures/fi2010_figure_04_classification_metrics.png`

## Interpretation

This evaluation confirms that real FI-2010 rows can be converted into market-state features, split chronologically without look-ahead leakage, and used for a simple market-state classification baseline. The result is intentionally a proof-of-concept evaluation rather than a production LMM benchmark. Because FI-2010 is normalised and does not contain explicit add/cancel/trade messages, it supports market-state modelling and trajectory-input preparation, but not full counterfactual institutional market-impact validation.