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
from .fi2010_adapter import (
    FI2010LoadResult,
    build_windows_from_fi2010,
    create_demo_fi2010_matrix,
    detect_fi2010_orientation,
    fi2010_samples_to_snapshots,
    find_fi2010_file,
    find_fi2010_zip_member,
    load_fi2010_array,
    load_fi2010_text,
    load_fi2010_zip,
    summarize_fi2010_loaded_data,
)
from .fi2010_evaluation import (
    classification_report,
    compute_fi2010_market_state_series,
    confusion_matrix,
    nearest_centroid_predict,
    run_fi2010_market_state_baseline,
)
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
    "FI2010LoadResult",
    "detect_fi2010_orientation",
    "load_fi2010_text",
    "load_fi2010_array",
    "fi2010_samples_to_snapshots",
    "summarize_fi2010_loaded_data",
    "build_windows_from_fi2010",
    "create_demo_fi2010_matrix",
    "find_fi2010_file",
    "find_fi2010_zip_member",
    "load_fi2010_zip",
    "classification_report",
    "confusion_matrix",
    "nearest_centroid_predict",
    "run_fi2010_market_state_baseline",
    "compute_fi2010_market_state_series",
]
