# MH6818 Group Project - Person 2 Package

Project title: **A Market Simulation Foundation Model for Investment Banking Trade Execution Decision Support**

This folder contains a report-ready Person 2 deliverable and a small executable validation prototype. The written sections focus on the proposed model architecture, training approach and Application 2: What-if Market Impact Analysis. The code is not a full MarS/LMM reproduction; it is a compact, testable proxy that demonstrates how market state, order flow and a user-injected order can be transformed into simulated trajectories and impact diagnostics.

## Contents

- `docs/person2_model_architecture_training.md`  
  Report-ready Section 3.1-3.4: model architecture, training objective, training process, data feeding and infrastructure assumptions.

- `docs/person2_enhanced_research_framework.md`  
  Professional research framing for Person 2, including research questions, formal problem formulation, hypothesis, ablation plan and prototype mapping.

- `docs/application2_what_if_market_impact.md`  
  Report-ready Section 5.2: what-if market impact analysis workflow, input/output, economic decision translation, metrics, risks and limitations.

- `docs/testing_protocol.md`  
  Full testing framework for the proposed foundation-model system plus the automated prototype tests included in this package.

- `docs/architecture_diagram.md`  
  Mermaid architecture diagram for the full market simulation foundation model.

- `docs/baseline_and_stress_results.md`  
  Report-ready baseline comparison and stress scenario results.

- `docs/fi2010_adapter_results.md`  
  Results from the dedicated FI-2010 adapter using the real nested FI-2010 zip file when available.

- `docs/fi2010_evaluation_results.md`  
  Evaluation metrics and visualization index for the real FI-2010 market-state baseline run.

- `src/market_sim_execution/`  
  Minimal research prototype with feature encoding, conditional trajectory simulation and impact analysis.

- `tests/`  
  Unit tests for data leakage prevention, feature construction, deterministic trajectory generation and counterfactual market-impact behavior.

- `scripts/run_what_if_demo.py`  
  Demo script that generates scenario comparison outputs under `outputs/`.

## How To Run

```powershell
python -m pytest
python scripts/run_what_if_demo.py
python scripts/run_baseline_comparison.py
python scripts/run_stress_scenarios.py
python scripts/run_visualizations.py
python scripts/run_fi2010_adapter_demo.py
python scripts/run_fi2010_evaluation_visualizations.py
```

The demo writes:

```text
outputs/what_if_demo_summary.json
outputs/baseline_comparison.json
outputs/baseline_comparison.csv
outputs/baseline_comparison.md
outputs/stress_scenarios.json
outputs/stress_scenarios.csv
outputs/stress_scenarios.md
outputs/visualization_results.md
outputs/figures/*.png
outputs/figures/*.svg
outputs/fi2010_adapter_summary.json
outputs/fi2010_adapter_summary.md
outputs/fi2010_adapter_feature_preview.csv
outputs/fi2010_evaluation_results.json
outputs/fi2010_evaluation_results.md
outputs/fi2010_evaluation_metrics.csv
outputs/fi2010_visualization_results.md
outputs/figures/fi2010_figure_*.png
outputs/figures/fi2010_figure_*.svg
```

To run the adapter on a real FI-2010 text file, place the file under `data/fi2010/`
or pass it explicitly:

```powershell
python scripts/run_fi2010_adapter_demo.py --data-path data\fi2010\Train_Dst_NoAuction_DecPre_CF_7.txt
```

## Research Boundary

The proposed full system is a foundation-model design for market simulation and investment-banking execution decision support. The included prototype is intentionally simplified: it validates the data interfaces, counterfactual workflow and testing logic without claiming to train a production-grade Large Market Model.
