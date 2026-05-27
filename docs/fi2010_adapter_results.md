# FI-2010 Adapter Results

## 1. Data Source

The project now includes a dedicated FI-2010 adapter. The actual dataset file used in the latest run is:

```text
data\fi2010_raw\BenchmarkDatasets.zip!
BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_7.txt
```

The original downloaded file from Fairdata/Etsin is a nested zip. The outer zip contains `BenchmarkDatasets.zip`, and the adapter reads the selected FI-2010 `.txt` member directly from that inner zip.

## 2. Why This Matters

Earlier prototype runs used controlled LOB-style synthetic data to demonstrate the what-if market-impact workflow. The FI-2010 adapter adds a real public LOB benchmark input channel. This strengthens the project because it shows that the Person 2 pipeline can process real FI-2010-format market-state data, not only manually constructed examples.

## 3. FI-2010 Format Handling

The metadata file states that FI-2010 `.txt` files contain:

- Rows 1-144: feature set.
- Rows 145-149: five classification labels for different prediction horizons.

The adapter therefore:

1. Reads the matrix in `features_as_rows` layout.
2. Transposes it into `samples_as_rows`.
3. Keeps all 144 features in memory.
4. Extracts the first 40 LOB price/volume features for the Person 2 market-state prototype.
5. Extracts the final five label rows as horizon labels.
6. Builds leakage-safe rolling windows for sequential market-state modelling.

## 4. Latest Run Result

Command:

```powershell
python scripts/run_fi2010_adapter_demo.py --data-path data\fi2010_raw\BenchmarkDatasets.zip --max-samples 10000
```

Summary:

| Metric | Result |
| --- | ---: |
| Source type | local_fi2010_zip_member |
| Original matrix shape | 149 x 10000 |
| Interpreted sample shape | 10000 x 149 |
| Total FI-2010 features loaded | 144 |
| LOB features used by prototype | 40 |
| Label columns | 5 |
| Mean relative spread | 20.4558 bps |
| Mean total depth | 20.00 |
| Mean order imbalance | 0.000000 |
| Realized volatility proxy | 109.0371 bps |
| Leakage-safe windows produced | 9986 |

Last-horizon label distribution:

| Label | Count |
| --- | ---: |
| 1 | 4281 |
| 2 | 2182 |
| 3 | 3537 |

## 5. Interpretation

The adapter successfully converts actual FI-2010 data into the same sequential market-state interface used by the Person 2 prototype. The output confirms that the project can now demonstrate LOB feature ingestion, label extraction and leakage-safe window construction on a real public dataset.

The values should be interpreted carefully because this run uses the Decimal Precision normalised FI-2010 file. Therefore prices and depth are normalised units, not raw exchange prices or share quantities. This is why the preview mid-price is around `0.266` and mean total depth is `20.00`. These values are still useful for feature construction and sequential modelling, but they should not be interpreted as literal trading prices or volumes.

## 6. Boundary

FI-2010 is useful for demonstrating market-state modelling and feature preparation. It does not contain full order-message data such as individual add/cancel/trade events or internal execution records. Therefore it supports the data-preparation and market-state side of Person 2, but it cannot fully validate counterfactual market impact from user-injected institutional orders. The what-if execution simulator still requires either synthetic controlled scenarios or production data with order-level messages and execution records.

