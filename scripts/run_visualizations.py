from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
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


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=COLORS["light_gray"], linewidth=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#ADB5BD")
    ax.spines["bottom"].set_color("#ADB5BD")
    ax.tick_params(colors=COLORS["ink"], labelsize=9)


def add_figure_header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(
        0.08,
        0.97,
        title,
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
        color=COLORS["ink"],
    )
    fig.text(
        0.08,
        0.925,
        subtitle,
        ha="left",
        va="top",
        fontsize=9,
        color=COLORS["gray"],
    )


def save_figure(fig: plt.Figure, stem: str) -> Sequence[Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    paths = [FIGURE_DIR / f"{stem}.png", FIGURE_DIR / f"{stem}.svg"]
    for path in paths:
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def annotate_bars(ax: plt.Axes, bars: Iterable[plt.Rectangle], suffix: str = "") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}{suffix}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=COLORS["ink"],
        )


def chart_strategy_what_if() -> Sequence[Path]:
    data = load_json(OUTPUT_DIR / "what_if_demo_summary.json")
    labels = [
        f"{row['instruction']['strategy']}\nH={row['instruction']['horizon_steps']}, A={row['instruction']['aggressiveness']}"
        for row in data
    ]
    expected = [row["summary"]["expected_cost_bps"] for row in data]
    p95 = [row["summary"]["p95_cost_bps"] for row in data]
    decisions = [row["summary"]["decision"]["action"] for row in data]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    style_axis(ax)
    bars_expected = ax.bar(
        x - width / 2,
        expected,
        width,
        label="Expected cost",
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.8,
    )
    bars_p95 = ax.bar(
        x + width / 2,
        p95,
        width,
        label="p95 tail cost",
        color=COLORS["coral"],
        edgecolor="white",
        linewidth=0.8,
    )
    annotate_bars(ax, bars_expected)
    annotate_bars(ax, bars_p95)

    for i, decision in enumerate(decisions):
        ax.text(
            i,
            max(expected[i], p95[i]) + 4,
            decision.replace("_", " "),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=COLORS["purple"] if decision == "defer_or_split" else COLORS["gray"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Implementation shortfall (bps)", fontsize=10, color=COLORS["ink"])
    add_figure_header(
        fig,
        "What-if Execution Strategy Impact",
        "Same 20,000-share buy order; higher urgency/front-loading increases cost and conservatism.",
    )
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, max(p95) * 1.28)
    fig.subplots_adjust(top=0.82)
    return save_figure(fig, "figure_01_strategy_what_if_cost")


def chart_baseline_comparison() -> Sequence[Path]:
    rows = load_json(OUTPUT_DIR / "baseline_comparison.json")
    label_map = {
        "foundation_simulation": "Foundation\nsimulation",
        "static_twap_proxy": "Static\nTWAP proxy",
        "visible_book_walk_proxy": "Visible\nbook-walk",
        "almgren_chriss_style_proxy": "AC-style\nproxy",
    }
    labels = [label_map.get(row["model"], row["model"]) for row in rows]
    expected = [row["expected_cost_bps"] for row in rows]
    p95 = [row["p95_cost_bps"] for row in rows]
    liquidity = [row["expected_min_liquidity_score"] for row in rows]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    style_axis(ax)
    bars_expected = ax.bar(
        x - width / 2,
        expected,
        width,
        label="Expected cost",
        color=COLORS["blue"],
        edgecolor="white",
    )
    bars_p95 = ax.bar(
        x + width / 2,
        p95,
        width,
        label="p95 cost",
        color=COLORS["gold"],
        edgecolor="white",
    )
    annotate_bars(ax, bars_expected)
    annotate_bars(ax, bars_p95)
    ax.set_ylabel("Cost estimate (bps)", fontsize=10, color=COLORS["ink"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(p95) * 1.35)

    ax2 = ax.twinx()
    ax2.plot(
        x,
        liquidity,
        color=COLORS["teal"],
        marker="o",
        linewidth=2.2,
        markersize=6,
        label="Liquidity score",
    )
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Minimum liquidity score", fontsize=10, color=COLORS["teal"])
    ax2.tick_params(axis="y", colors=COLORS["teal"], labelsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("#ADB5BD")

    add_figure_header(
        fig,
        "Foundation Simulation vs Static Execution Baselines",
        "Static baselines give point estimates; the foundation simulator prices path-dependent liquidity feedback.",
    )
    lines, labels_left = ax.get_legend_handles_labels()
    lines2, labels_right = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels_left + labels_right, frameon=False, loc="upper right")
    fig.subplots_adjust(top=0.82)
    return save_figure(fig, "figure_02_baseline_comparison")


def chart_stress_dashboard() -> Sequence[Path]:
    rows = load_json(OUTPUT_DIR / "stress_scenarios.json")
    labels = [row["scenario"].replace("_", "\n") for row in rows]
    expected = [row["expected_cost_bps"] for row in rows]
    p95 = [row["p95_cost_bps"] for row in rows]
    liquidity = [row["expected_min_liquidity_score"] for row in rows]
    decisions = [row["decision"].replace("_", " ") for row in rows]

    x = np.arange(len(labels))
    width = 0.34
    fig, (ax_cost, ax_liq) = plt.subplots(
        2,
        1,
        figsize=(10.8, 8.2),
        gridspec_kw={"height_ratios": [2.0, 1.2], "hspace": 0.36},
    )
    style_axis(ax_cost)
    style_axis(ax_liq)

    bars_expected = ax_cost.bar(
        x - width / 2,
        expected,
        width,
        label="Expected cost",
        color=COLORS["blue"],
        edgecolor="white",
    )
    bars_p95 = ax_cost.bar(
        x + width / 2,
        p95,
        width,
        label="p95 cost",
        color=COLORS["coral"],
        edgecolor="white",
    )
    annotate_bars(ax_cost, bars_expected)
    annotate_bars(ax_cost, bars_p95)
    ax_cost.set_xticks(x)
    ax_cost.set_xticklabels(labels)
    ax_cost.set_ylabel("Implementation shortfall (bps)", fontsize=10, color=COLORS["ink"])
    add_figure_header(
        fig,
        "Stress Scenario Cost Distribution",
        "Same order under different market regimes; stressed states raise expected or tail cost.",
    )
    ax_cost.legend(frameon=False, loc="upper left")
    ax_cost.set_ylim(0, max(p95) * 1.16)

    decision_colors = [
        COLORS["purple"] if "defer" in decision else COLORS["gray"] for decision in decisions
    ]
    bars_liq = ax_liq.bar(x, liquidity, color=decision_colors, edgecolor="white", linewidth=0.8)
    annotate_bars(ax_liq, bars_liq)
    ax_liq.axhline(0.45, color=COLORS["coral"], linestyle="--", linewidth=1.4)
    ax_liq.text(
        len(labels) - 0.95,
        0.48,
        "risk threshold",
        color=COLORS["coral"],
        fontsize=8,
        ha="right",
    )
    for i, decision in enumerate(decisions):
        ax_liq.text(
            i,
            min(liquidity[i] + 0.1, 1.05),
            decision,
            ha="center",
            va="bottom",
            fontsize=8,
            color=COLORS["ink"],
        )
    ax_liq.set_ylabel("Liquidity score", fontsize=10, color=COLORS["ink"])
    ax_liq.set_xticks(x)
    ax_liq.set_xticklabels(labels)
    ax_liq.set_ylim(0, 1.15)
    ax_liq.set_title("Liquidity and Decision Signal", fontsize=12, fontweight="bold", loc="left")
    fig.subplots_adjust(top=0.84)
    return save_figure(fig, "figure_03_stress_scenario_dashboard")


def _normalize(values: Sequence[float], reverse: bool = False) -> np.ndarray:
    array = np.array(values, dtype=float)
    min_value = float(array.min())
    max_value = float(array.max())
    if max_value == min_value:
        scaled = np.zeros_like(array)
    else:
        scaled = (array - min_value) / (max_value - min_value)
    return 1.0 - scaled if reverse else scaled


def chart_stress_risk_heatmap() -> Sequence[Path]:
    rows = load_json(OUTPUT_DIR / "stress_scenarios.json")
    scenarios = [row["scenario"].replace("_", "\n") for row in rows]
    metrics = [
        ("Expected\ncost", [row["expected_cost_bps"] for row in rows], False),
        ("p95\ncost", [row["p95_cost_bps"] for row in rows], False),
        ("Spread\nwidening", [row["expected_max_spread"] for row in rows], False),
        ("Depth\nrisk", [row["expected_min_depth"] for row in rows], True),
        ("Liquidity\nrisk", [row["expected_min_liquidity_score"] for row in rows], True),
    ]
    matrix = np.vstack([_normalize(values, reverse=reverse) for _, values, reverse in metrics])

    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    image = ax.imshow(matrix, cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels(scenarios, fontsize=9)
    ax.set_yticks(np.arange(len(metrics)))
    ax.set_yticklabels([metric[0] for metric in metrics], fontsize=9)
    ax.tick_params(top=False, bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            color = "white" if value > 0.55 else COLORS["ink"]
            ax.text(
                col_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=color,
                fontsize=8,
                fontweight="bold" if value > 0.7 else "normal",
            )

    add_figure_header(
        fig,
        "Normalised Stress Risk Heatmap",
        "Darker cells indicate higher relative execution risk within the tested scenarios.",
    )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    colorbar.set_label("Relative risk score", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    fig.subplots_adjust(top=0.82)
    return save_figure(fig, "figure_04_stress_risk_heatmap")


def write_figure_index(created_paths: Sequence[Path]) -> Path:
    grouped: dict[str, list[Path]] = {}
    for path in created_paths:
        grouped.setdefault(path.stem, []).append(path)

    lines = [
        "# Visualization Results",
        "",
        "These figures are generated from the prototype outputs and are ready to insert into the final report.",
        "",
    ]
    figure_descriptions: Mapping[str, str] = {
        "figure_01_strategy_what_if_cost": "Compares expected and p95 cost across execution schedules for the same parent order.",
        "figure_02_baseline_comparison": "Compares the foundation simulation with static execution-cost baselines.",
        "figure_03_stress_scenario_dashboard": "Shows cost and liquidity diagnostics across market stress regimes.",
        "figure_04_stress_risk_heatmap": "Normalises scenario metrics into a compact relative-risk heatmap.",
    }
    for stem in sorted(grouped):
        png = next(path for path in grouped[stem] if path.suffix == ".png")
        lines.extend(
            [
                f"## {stem}",
                "",
                figure_descriptions.get(stem, ""),
                "",
                f"![{stem}](figures/{png.name})",
                "",
                "Files:",
            ]
        )
        for path in sorted(grouped[stem], key=lambda item: item.suffix):
            lines.append(f"- `figures/{path.name}`")
        lines.append("")

    index_path = OUTPUT_DIR / "visualization_results.md"
    index_path.write_text("\n".join(lines), encoding="utf-8")
    return index_path


def main() -> None:
    required_files = [
        OUTPUT_DIR / "what_if_demo_summary.json",
        OUTPUT_DIR / "baseline_comparison.json",
        OUTPUT_DIR / "stress_scenarios.json",
    ]
    missing = [path for path in required_files if not path.exists()]
    if missing:
        names = ", ".join(str(path.relative_to(ROOT)) for path in missing)
        raise FileNotFoundError(f"Missing result files: {names}")

    created_paths: list[Path] = []
    for maker in (
        chart_strategy_what_if,
        chart_baseline_comparison,
        chart_stress_dashboard,
        chart_stress_risk_heatmap,
    ):
        created_paths.extend(maker())

    index_path = write_figure_index(created_paths)
    print(f"Wrote {index_path.relative_to(ROOT)}")
    for path in created_paths:
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Visualization failed: {exc}", file=sys.stderr)
        raise
