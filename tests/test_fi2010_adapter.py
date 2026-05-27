import zipfile

import numpy as np

from market_sim_execution import (
    build_windows_from_fi2010,
    create_demo_fi2010_matrix,
    detect_fi2010_orientation,
    fi2010_samples_to_snapshots,
    find_fi2010_zip_member,
    load_fi2010_array,
    load_fi2010_zip,
    summarize_fi2010_loaded_data,
)


def test_detects_fi2010_features_as_rows_layout() -> None:
    matrix = create_demo_fi2010_matrix(sample_count=20)

    assert matrix.shape == (45, 20)
    assert detect_fi2010_orientation(matrix) == "features_as_rows"


def test_loads_lob_features_and_labels_from_fi2010_matrix() -> None:
    matrix = create_demo_fi2010_matrix(sample_count=30)

    loaded = load_fi2010_array(matrix)

    assert loaded.samples.shape == (30, 40)
    assert loaded.all_features.shape == (30, 40)
    assert loaded.labels is not None
    assert loaded.labels.shape == (30, 5)
    assert loaded.orientation == "features_as_rows"


def test_converts_fi2010_rows_to_lob_snapshots() -> None:
    loaded = load_fi2010_array(create_demo_fi2010_matrix(sample_count=8))

    snapshots = fi2010_samples_to_snapshots(loaded.samples, max_snapshots=5)

    assert len(snapshots) == 5
    assert snapshots[0].best_bid < snapshots[0].best_ask
    assert snapshots[0].spread > 0
    assert snapshots[0].depth_levels == 10


def test_summarizes_fi2010_loaded_data_and_builds_windows() -> None:
    loaded = load_fi2010_array(create_demo_fi2010_matrix(sample_count=50))

    summary = summarize_fi2010_loaded_data(loaded)
    windows = build_windows_from_fi2010(loaded, lookback=10, horizon=5)

    assert summary["sample_count"] == 50
    assert summary["lob_feature_count_used"] == 40
    assert summary["label_count"] == 5
    assert summary["mean_relative_spread_bps"] > 0
    assert windows["window_count"] == 36
    assert len(windows["feature_preview"]) == 5


def test_loads_official_149_row_layout_with_144_features_and_5_labels() -> None:
    demo = create_demo_fi2010_matrix(sample_count=12)
    official_like = np.zeros((149, 12))
    official_like[:40, :] = demo[:40, :]
    official_like[40:144, :] = 0.5
    official_like[144:149, :] = demo[40:45, :]

    loaded = load_fi2010_array(official_like)

    assert loaded.samples.shape == (12, 40)
    assert loaded.all_features.shape == (12, 144)
    assert loaded.labels is not None
    assert loaded.labels.shape == (12, 5)


def test_loads_fi2010_member_directly_from_zip(tmp_path) -> None:
    matrix = create_demo_fi2010_matrix(sample_count=16)
    text = "\n".join(" ".join(f"{value:.8f}" for value in row) for row in matrix)
    zip_path = tmp_path / "BenchmarkDatasets.zip"
    member = (
        "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/"
        "NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_7.txt"
    )
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(member, text)

    assert find_fi2010_zip_member(zip_path) == member
    loaded = load_fi2010_zip(zip_path, max_samples=10)

    assert loaded.source_type == "local_fi2010_zip_member"
    assert loaded.samples.shape == (10, 40)
    assert loaded.labels is not None
    assert loaded.labels.shape == (10, 5)
