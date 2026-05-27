import numpy as np

from market_sim_execution import (
    classification_report,
    compute_fi2010_market_state_series,
    create_demo_fi2010_matrix,
    load_fi2010_array,
    run_fi2010_market_state_baseline,
)


def test_classification_report_returns_accuracy_macro_f1_and_confusion_matrix() -> None:
    actual = np.asarray([1, 1, 2, 2, 3, 3])
    predicted = np.asarray([1, 2, 2, 2, 3, 1])

    report = classification_report(actual, predicted)

    assert report["accuracy"] == 4 / 6
    assert 0 <= report["macro_f1"] <= 1
    assert report["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_fi2010_market_state_baseline_runs_on_loaded_matrix() -> None:
    loaded = load_fi2010_array(create_demo_fi2010_matrix(sample_count=90))

    result = run_fi2010_market_state_baseline(loaded, train_fraction=0.7)

    assert result["train_samples"] == 62
    assert result["test_samples"] == 28
    assert "majority_baseline" in result
    assert "nearest_centroid_baseline" in result
    assert 0 <= result["nearest_centroid_baseline"]["accuracy"] <= 1
    assert result["nearest_centroid_baseline"]["labels"] == [1, 2, 3]


def test_fi2010_market_state_series_contains_plot_ready_arrays() -> None:
    loaded = load_fi2010_array(create_demo_fi2010_matrix(sample_count=25))

    series = compute_fi2010_market_state_series(loaded, max_samples=20)

    assert len(series["mid_price"]) == 20
    assert len(series["relative_spread_bps"]) == 20
    assert len(series["mid_return_bps"]) == 19
    assert min(series["relative_spread_bps"]) > 0

