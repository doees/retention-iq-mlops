from pathlib import Path

from src.data_loader import load_or_build_dataset
from src.drift_monitor import evaluate_drift, simulate_drifted_batch


def test_drift_healthy_vs_severe_shift(tmp_path: Path):
    df, _ = load_or_build_dataset(tmp_path, prefer_download=False)
    ref = df.head(1000).reset_index(drop=True)

    clean_batch = simulate_drifted_batch(ref, intensity=0.0, n_rows=400, seed=10)
    healthy_report = evaluate_drift(ref, clean_batch)
    assert healthy_report["overall_status"] == "healthy"
    assert healthy_report["retrain_recommended"] is False
    assert healthy_report["overall_psi_mean"] < 0.10

    drifted_batch = simulate_drifted_batch(ref, intensity=0.9, n_rows=400, seed=11)
    drift_report = evaluate_drift(ref, drifted_batch)
    assert drift_report["overall_status"] == "drift_detected"
    assert drift_report["retrain_recommended"] is True
    assert drift_report["drifted_feature_count"] >= 1
