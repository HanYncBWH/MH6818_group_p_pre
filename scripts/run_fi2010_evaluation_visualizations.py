from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from market_sim_execution import (  # noqa: E402
    build_windows_from_fi2010,
    compute_fi2010_market_state_series,
    find_fi2010_file,
    load_fi2010_text,
    load_fi2010_zip,
    run_fi2010_market_state_baseline,
    summarize_fi2010_loaded_data,
)

OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

COLORS = {
    "blue": "#1B4965",
    "teal": "#2A9D8F",
    "coral": "#E56B6F",
    "gold": "#F4A261",
    "purple": "#6D597A",
    "gray": "#6C757D",
    "light_gray": "#E9ECEF",
    "ink": "#202124",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and visualise real FI-2010 data.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to BenchmarkDatasets.zip or a FI-2010 .txt file.",
    )
    parser.add_argument("--max-samples", type=int, default=10_000)
    parser.add_argument("--lookback", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=5)
    return parser.parse_args()


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=COLORS["light_gray"], linewidth=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#ADB5BD")
    ax.spines["bottom"].set_color("#ADB5BD")
    ax.tick_params(colors=COLORS["ink"], labelsize=9)


def add_header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.08, 0.97, title, ha="left", va="top", fontsize=15, fontweight="bold", color=COLORS["ink"])
    fig.text(0.08, 0.925, subtitle, ha="left", va="top", fontsize=9, color=COLORS["gray"])


def save_figure(fig: plt.Figure, stem: str) -> list[Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    paths = [FIGURE_DIR / f"{stem}.png", FIGURE_DIR / f"{stem}.svg"]
    for path in paths:
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def load_dataset(data_path: Path | None, max_samples: int):
    source_path = data_path or find_fi2010_file([ROOT / "data" / "fi2010", ROOT])
    if source_path is None:
        zip_candidate = ROOT / "data" / "fi2010_raw" / "BenchmarkDatasets.zip"
        if zip_candidate.exists():
            source_path = zip_candidate
    if source_path is None or not source_path.exists():
        raise FileNotFoundError("No FI-2010 .txt or BenchmarkDatasets.zip file found.")
    if source_path.suffix.lower() == ".zip":
        return load_fi2010_zip(source_path, max_samples=max_samples)
    return load_fi2010_text(source_path, max_samples=max_samples)


def chart_label_distribution(result: Mapping[str, object]) -> Sequence[Path]:
    summary = result["summary"]
    evaluation = result["baseline_evaluation"]
    full_dist = {int(k): v for k, v in summary["last_horizon_label_distribution"].items()}
    train_dist = {int(k): v for k, v in evaluation["train_label_distribution"].items()}
    test_dist = {int(k): v for k, v in evaluation["test_label_distribution"].items()}
    labels = [1, 2, 3]
    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    style_axis(ax)
    bars_full = ax.bar(x - width, [full_dist.get(label, 0) for label in labels], width, label="Full sample", color=COLORS["blue"])
    bars_train = ax.bar(x, [train_dist.get(label, 0) for label in labels], width, label="Train split", color=COLORS["teal"])
    bars_test = ax.bar(x + width, [test_dist.get(label, 0) for label in labels], width, label="Test split", color=COLORS["gold"])
    for bars in (bars_full, bars_train, bars_test):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["1: up", "2: stationary", "3: down"])
    ax.set_ylabel("Sample count", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    add_header(fig, "FI-2010 Label Distribution", "Last-horizon labels from the real NoAuction DecPre CF_7 testing file.")
    fig.subplots_adjust(top=0.82)
    return save_figure(fig, "fi2010_figure_01_label_distribution")


def chart_market_state_series(result: Mapping[str, object]) -> Sequence[Path]:
    series = result["market_state_series"]
    spread = np.asarray(series["relative_spread_bps"], dtype=float)
    returns = np.asarray(series["mid_return_bps"], dtype=float)
    if len(returns):
        lower, upper = np.percentile(returns, [1, 99])
        returns_for_plot = np.clip(returns, lower, upper)
    else:
        returns_for_plot = returns
    sample_axis = np.arange(len(spread))
    return_axis = np.arange(len(returns_for_plot))

    fig, (ax_spread, ax_return) = plt.subplots(2, 1, figsize=(10.5, 7.2), gridspec_kw={"hspace": 0.34})
    style_axis(ax_spread)
    style_axis(ax_return)
    ax_spread.plot(sample_axis, spread, color=COLORS["blue"], linewidth=1.2)
    ax_spread.axhline(np.median(spread), color=COLORS["gold"], linestyle="--", linewidth=1.4, label="Median spread")
    ax_spread.set_ylabel("Relative spread (bps)", fontsize=10)
    ax_spread.legend(frameon=False, loc="upper right")

    ax_return.plot(return_axis, returns_for_plot, color=COLORS["coral"], linewidth=0.9)
    ax_return.axhline(0, color=COLORS["gray"], linewidth=1)
    ax_return.set_ylabel("Mid return (bps)\n1%-99% clipped", fontsize=10)
    ax_return.set_xlabel("Chronological sample index", fontsize=10)
    add_header(
        fig,
        "FI-2010 Market-State Diagnostics",
        "Spread and mid-return behaviour after FI-2010 conversion; returns are clipped for readable plotting.",
    )
    fig.subplots_adjust(top=0.83)
    return save_figure(fig, "fi2010_figure_02_market_state_diagnostics")


def chart_confusion_matrix(result: Mapping[str, object]) -> Sequence[Path]:
    report = result["baseline_evaluation"]["nearest_centroid_baseline"]
    matrix = np.asarray(report["confusion_matrix"], dtype=int)
    labels = report["labels"]
    fig, ax = plt.subplots(figsize=(7.8, 6.4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels([f"Pred {label}" for label in labels])
    ax.set_yticklabels([f"Actual {label}" for label in labels])
    ax.tick_params(top=False, bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    threshold = matrix.max() * 0.55 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if matrix[i, j] > threshold else COLORS["ink"], fontsize=11, fontweight="bold")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Count", fontsize=9)
    add_header(fig, "FI-2010 Baseline Confusion Matrix", "Nearest-centroid baseline on chronological test split, using all 144 FI-2010 features.")
    fig.subplots_adjust(top=0.80)
    return save_figure(fig, "fi2010_figure_03_baseline_confusion_matrix")


def chart_classification_metrics(result: Mapping[str, object]) -> Sequence[Path]:
    evaluation = result["baseline_evaluation"]
    majority = evaluation["majority_baseline"]
    centroid = evaluation["nearest_centroid_baseline"]
    metrics = ["accuracy", "macro_f1"]
    x = np.arange(len(metrics))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    style_axis(ax)
    bars_majority = ax.bar(x - width / 2, [majority[m] for m in metrics], width, label="Majority baseline", color=COLORS["gray"])
    bars_centroid = ax.bar(x + width / 2, [centroid[m] for m in metrics], width, label="Nearest centroid", color=COLORS["blue"])
    for bars in (bars_majority, bars_centroid):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Macro F1"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    add_header(fig, "FI-2010 Baseline Classification Evaluation", "Proof-of-concept market-state modelling on real FI-2010 labels.")
    fig.subplots_adjust(top=0.82)
    return save_figure(fig, "fi2010_figure_04_classification_metrics")


def write_results(result: Mapping[str, object]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    json_path = OUTPUT_DIR / "fi2010_evaluation_results.json"
    md_path = OUTPUT_DIR / "fi2010_evaluation_results.md"
    csv_path = OUTPUT_DIR / "fi2010_evaluation_metrics.csv"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    evaluation = result["baseline_evaluation"]
    rows = [
        {
            "model": "majority_baseline",
            "accuracy": evaluation["majority_baseline"]["accuracy"],
            "macro_f1": evaluation["majority_baseline"]["macro_f1"],
        },
        {
            "model": "nearest_centroid_baseline",
            "accuracy": evaluation["nearest_centroid_baseline"]["accuracy"],
            "macro_f1": evaluation["nearest_centroid_baseline"]["macro_f1"],
        },
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["model", "accuracy", "macro_f1"])
        writer.writeheader()
        writer.writerows(rows)

    summary = result["summary"]
    windows = result["windows"]
    centroid = evaluation["nearest_centroid_baseline"]
    majority = evaluation["majority_baseline"]
    lines = [
        "# FI-2010 Evaluation and Visualization Results",
        "",
        "This result uses the real FI-2010 nested zip file, not synthetic data.",
        "",
        "## Dataset Run",
        "",
        f"- Source: `{summary['source_path']}`",
        f"- Samples evaluated: `{summary['sample_count']}`",
        f"- Original matrix shape: `{summary['original_shape']}`",
        f"- Total FI-2010 features loaded: `{summary['total_feature_count_loaded']}`",
        f"- LOB features used by snapshot adapter: `{summary['lob_feature_count_used']}`",
        f"- Leakage-safe windows produced: `{windows['window_count']}`",
        "",
        "## Market-State Diagnostics",
        "",
        f"- Mean relative spread: `{summary['mean_relative_spread_bps']:.4f} bps`",
        f"- Realized volatility proxy: `{summary['realized_volatility_proxy_bps']:.4f} bps`",
        f"- Last-horizon label distribution: `{summary['last_horizon_label_distribution']}`",
        "",
        "## Baseline Market-State Classification",
        "",
        "| Model | Accuracy | Macro F1 |",
        "| --- | ---: | ---: |",
        f"| Majority class baseline | {majority['accuracy']:.4f} | {majority['macro_f1']:.4f} |",
        f"| Nearest-centroid baseline | {centroid['accuracy']:.4f} | {centroid['macro_f1']:.4f} |",
        "",
        "## Figures",
        "",
        "- `outputs/figures/fi2010_figure_01_label_distribution.png`",
        "- `outputs/figures/fi2010_figure_02_market_state_diagnostics.png`",
        "- `outputs/figures/fi2010_figure_03_baseline_confusion_matrix.png`",
        "- `outputs/figures/fi2010_figure_04_classification_metrics.png`",
        "",
        "## Interpretation",
        "",
        "This evaluation confirms that real FI-2010 rows can be converted into market-state features, split chronologically without look-ahead leakage, and used for a simple market-state classification baseline. The result is intentionally a proof-of-concept evaluation rather than a production LMM benchmark. Because FI-2010 is normalised and does not contain explicit add/cancel/trade messages, it supports market-state modelling and trajectory-input preparation, but not full counterfactual institutional market-impact validation.",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")


def write_figure_index(paths: Sequence[Path]) -> None:
    index_path = OUTPUT_DIR / "fi2010_visualization_results.md"
    lines = [
        "# FI-2010 Visualization Results",
        "",
        "These figures are generated from the real FI-2010 adapter/evaluation run.",
        "",
    ]
    for path in sorted([p for p in paths if p.suffix == ".png"]):
        lines.extend([f"## {path.stem}", "", f"![{path.stem}](figures/{path.name})", ""])
    index_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    loaded = load_dataset(args.data_path, args.max_samples)
    summary = dict(summarize_fi2010_loaded_data(loaded, max_snapshots=args.max_samples))
    windows = dict(build_windows_from_fi2010(loaded, lookback=args.lookback, horizon=args.horizon, max_snapshots=args.max_samples))
    baseline = dict(run_fi2010_market_state_baseline(loaded, horizon_index=-1, train_fraction=0.7, use_all_features=True))
    series = dict(compute_fi2010_market_state_series(loaded, max_samples=args.max_samples))
    result = {
        "summary": summary,
        "windows": windows,
        "baseline_evaluation": baseline,
        "market_state_series": series,
    }
    write_results(result)
    paths: list[Path] = []
    for maker in (
        chart_label_distribution,
        chart_market_state_series,
        chart_confusion_matrix,
        chart_classification_metrics,
    ):
        paths.extend(maker(result))
    write_figure_index(paths)
    print("Wrote outputs\\fi2010_evaluation_results.json")
    print("Wrote outputs\\fi2010_evaluation_results.md")
    print("Wrote outputs\\fi2010_evaluation_metrics.csv")
    print("Wrote outputs\\fi2010_visualization_results.md")
    for path in paths:
        print(f"Wrote {path.relative_to(ROOT)}")
    print(f"majority_accuracy={baseline['majority_baseline']['accuracy']:.4f}")
    print(f"nearest_centroid_accuracy={baseline['nearest_centroid_baseline']['accuracy']:.4f}")
    print(f"nearest_centroid_macro_f1={baseline['nearest_centroid_baseline']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
