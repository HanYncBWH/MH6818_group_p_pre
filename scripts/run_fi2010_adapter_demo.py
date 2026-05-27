from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from market_sim_execution import (  # noqa: E402
    build_windows_from_fi2010,
    create_demo_fi2010_matrix,
    find_fi2010_file,
    load_fi2010_array,
    load_fi2010_text,
    load_fi2010_zip,
    summarize_fi2010_loaded_data,
)


def _write_markdown(summary: dict, windows: dict, output_path: Path) -> None:
    label_distribution = summary.get("last_horizon_label_distribution", {})
    lines = [
        "# FI-2010 Adapter Demo Result",
        "",
        "This output validates the FI-2010 adapter used by the Person 2 prototype.",
        "",
        "## Data Source",
        "",
        f"- Source type: `{summary['source_type']}`",
        f"- Source path: `{summary.get('source_path')}`",
        f"- Original matrix shape: `{summary['original_shape']}`",
        f"- Interpreted sample shape: `{summary['interpreted_shape']}`",
        f"- Orientation: `{summary['orientation']}`",
        "",
        "## Feature Summary",
        "",
        f"- Samples loaded: `{summary['sample_count']}`",
        f"- Total FI-2010 features loaded: `{summary['total_feature_count_loaded']}`",
        f"- LOB features used by prototype: `{summary['lob_feature_count_used']}`",
        f"- Label columns: `{summary['label_count']}`",
        f"- Mean relative spread: `{summary['mean_relative_spread_bps']:.4f} bps`",
        f"- Mean total depth: `{summary['mean_total_depth']:.2f}`",
        f"- Mean order imbalance: `{summary['mean_order_imbalance']:.6f}`",
        f"- Realized volatility proxy: `{summary['realized_volatility_proxy_bps']:.4f} bps`",
        f"- Last-horizon label distribution: `{label_distribution}`",
        "",
        "## Leakage-Safe Window Construction",
        "",
        f"- Lookback: `{windows['lookback']}`",
        f"- Horizon: `{windows['horizon']}`",
        f"- Snapshots used: `{windows['snapshot_count']}`",
        f"- Training windows produced: `{windows['window_count']}`",
        "",
        "## Interpretation",
        "",
        "The adapter successfully converts FI-2010-format LOB rows into the same market-state feature structure used by the Person 2 simulator. FI-2010 does not contain explicit order add/cancel/trade messages, so this loader supports LOB-state modelling and leakage-safe sequence construction rather than full order-level market impact replay.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_preview_csv(windows: dict, output_path: Path) -> None:
    preview = windows["feature_preview"]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(preview[0].keys()))
        writer.writeheader()
        writer.writerows(preview)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FI-2010 adapter demo.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to a FI-2010 .txt file or BenchmarkDatasets.zip.",
    )
    parser.add_argument("--max-samples", type=int, default=2_000)
    parser.add_argument("--lookback", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    source_path = args.data_path or find_fi2010_file([ROOT / "data" / "fi2010", ROOT])
    if source_path is None:
        zip_candidate = ROOT / "data" / "fi2010_raw" / "BenchmarkDatasets.zip"
        if zip_candidate.exists():
            source_path = zip_candidate

    if source_path is not None and source_path.exists() and source_path.suffix.lower() == ".zip":
        loaded = load_fi2010_zip(source_path, max_samples=args.max_samples)
    elif source_path is not None and source_path.exists() and source_path.suffix.lower() == ".txt":
        loaded = load_fi2010_text(
            source_path,
            max_samples=args.max_samples,
            source_type="local_fi2010_file",
        )
    else:
        demo_matrix = create_demo_fi2010_matrix(sample_count=min(args.max_samples, 240))
        demo_path = output_dir / "fi2010_adapter_demo_input.txt"
        np.savetxt(demo_path, demo_matrix, fmt="%.8f")
        loaded = load_fi2010_array(
            demo_matrix,
            max_samples=args.max_samples,
            source_path=str(demo_path),
            source_type="generated_fi2010_format_demo_fixture",
        )

    summary = dict(summarize_fi2010_loaded_data(loaded, max_snapshots=args.max_samples))
    windows = dict(
        build_windows_from_fi2010(
            loaded,
            lookback=args.lookback,
            horizon=args.horizon,
            max_snapshots=args.max_samples,
        )
    )
    result = {"summary": summary, "windows": windows}

    json_path = output_dir / "fi2010_adapter_summary.json"
    md_path = output_dir / "fi2010_adapter_summary.md"
    csv_path = output_dir / "fi2010_adapter_feature_preview.csv"

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_markdown(summary, windows, md_path)
    _write_preview_csv(windows, csv_path)

    print(f"Wrote {json_path.relative_to(ROOT)}")
    print(f"Wrote {md_path.relative_to(ROOT)}")
    print(f"Wrote {csv_path.relative_to(ROOT)}")
    print(f"source_type={summary['source_type']}")
    print(f"sample_count={summary['sample_count']}")
    print(f"total_feature_count_loaded={summary['total_feature_count_loaded']}")
    print(f"lob_feature_count_used={summary['lob_feature_count_used']}")
    print(f"window_count={windows['window_count']}")
    print(f"mean_relative_spread_bps={summary['mean_relative_spread_bps']:.4f}")
    print(f"realized_volatility_proxy_bps={summary['realized_volatility_proxy_bps']:.4f}")


if __name__ == "__main__":
    main()
