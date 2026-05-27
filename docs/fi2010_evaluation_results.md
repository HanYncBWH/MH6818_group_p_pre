# FI-2010 Evaluation and Visualization Results

## 1. Scope

This evaluation uses the real FI-2010 nested zip file, not synthetic data. It evaluates whether the project can ingest FI-2010 market-state data, construct leakage-safe sequential windows and run a simple market-state classification baseline.

This is not a full market-impact validation because FI-2010 does not contain explicit order add/cancel/trade messages or internal execution records.

## 2. Dataset Run

Source:

```text
data\fi2010_raw\BenchmarkDatasets.zip!
BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_7.txt
```

| Item | Result |
| --- | ---: |
| Samples evaluated | 10000 |
| Original matrix shape | 149 x 10000 |
| Interpreted sample shape | 10000 x 149 |
| Total FI-2010 features loaded | 144 |
| LOB features used by snapshot adapter | 40 |
| Label columns | 5 |
| Leakage-safe windows produced | 9986 |

## 3. Market-State Diagnostics

| Metric | Result |
| --- | ---: |
| Mean relative spread | 17.6865 bps |
| Mean total depth | 20.00 |
| Mean order imbalance | 0.000000 |
| Realized volatility proxy | 77.1113 bps |

Last-horizon label distribution:

| Label | Interpretation | Count |
| --- | --- | ---: |
| 1 | Up movement | 4281 |
| 2 | Stationary | 2182 |
| 3 | Down movement | 3537 |

## 4. Baseline Market-State Classification

The evaluation uses a chronological 70/30 train-test split to avoid look-ahead leakage. The baseline task predicts the last-horizon FI-2010 label using the 144 loaded features.

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Majority class baseline | 0.3257 | 0.1638 |
| Nearest-centroid baseline | 0.3730 | 0.1811 |

Interpretation: the simple nearest-centroid baseline modestly improves accuracy over the train-majority baseline but still has weak macro-F1. This is useful because it shows why a richer sequence model or foundation-model approach is needed. A simple static classifier does not fully capture the temporal and nonlinear structure of LOB states.

## 5. Visualization Outputs

The following figures were generated from the real FI-2010 run:

| Figure | File |
| --- | --- |
| Label distribution | `outputs/figures/fi2010_figure_01_label_distribution.png` |
| Market-state diagnostics | `outputs/figures/fi2010_figure_02_market_state_diagnostics.png` |
| Baseline confusion matrix | `outputs/figures/fi2010_figure_03_baseline_confusion_matrix.png` |
| Classification metrics | `outputs/figures/fi2010_figure_04_classification_metrics.png` |

SVG versions are also available in the same folder for higher-resolution report or slide editing.

## 6. Report-Ready Claim

The FI-2010 evaluation strengthens the Person 2 contribution by showing that the proposed market-state pipeline can process a real public LOB benchmark. The adapter loads the official 144-feature / 5-label FI-2010 layout, converts the first 40 LOB price-volume features into market snapshots, builds leakage-safe sequential windows and evaluates a simple chronological baseline. The modest baseline performance supports the project motivation: static market-state classification is limited, while a conditional trajectory model is better aligned with execution decision support.

