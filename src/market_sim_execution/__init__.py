"""Research prototype for market simulation based execution decision support."""

from .features import build_training_windows, compute_microstructure_features, sequence_to_model_input
from .generator import ConditionalTrajectoryGenerator
from .impact import compare_scenarios, run_what_if_analysis, summarize_trajectories
from .baselines import (
    almgren_chriss_style_proxy,
    compare_foundation_model_to_baselines,
    rows_to_markdown_table,
    static_twap_cost_proxy,
    visible_book_walk_proxy,
)
from .scenarios import StressScenario, build_stress_scenarios, run_stress_scenario_analysis
from .types import LOBSnapshot, MarketTrajectoryPoint, OrderEvent, TradeInstruction

__all__ = [
    "LOBSnapshot",
    "OrderEvent",
    "TradeInstruction",
    "MarketTrajectoryPoint",
    "compute_microstructure_features",
    "sequence_to_model_input",
    "build_training_windows",
    "ConditionalTrajectoryGenerator",
    "run_what_if_analysis",
    "compare_scenarios",
    "summarize_trajectories",
    "static_twap_cost_proxy",
    "visible_book_walk_proxy",
    "almgren_chriss_style_proxy",
    "compare_foundation_model_to_baselines",
    "rows_to_markdown_table",
    "StressScenario",
    "build_stress_scenarios",
    "run_stress_scenario_analysis",
]
