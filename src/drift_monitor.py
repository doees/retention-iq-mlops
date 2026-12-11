from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.data_loader import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index (PSI) using reference quantile bin edges."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, buckets + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-6, None)
    act_pct = np.clip(act_counts / max(1, len(actual)), 1e-6, None)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return round(float(max(0.0, psi)), 4)


def compute_ks_test(expected: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(expected) == 0 or len(actual) == 0:
        return 0.0, 1.0
    res = stats.ks_2samp(expected, actual)
    return round(float(res.statistic), 4), round(float(res.pvalue), 6)


def compute_categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    exp_dist = expected.astype(str).value_counts(normalize=True)
    act_dist = actual.astype(str).value_counts(normalize=True)
    all_cats = sorted(set(exp_dist.index) | set(act_dist.index))
    psi = 0.0
    for cat in all_cats:
        e = max(1e-6, float(exp_dist.get(cat, 0.0)))
        a = max(1e-6, float(act_dist.get(cat, 0.0)))
        psi += (a - e) * np.log(a / e)
    return round(float(max(0.0, psi)), 4)


def _psi_status(psi_val: float) -> str:
    if psi_val >= 0.25:
        return "drift_detected"
    if psi_val >= 0.10:
        return "warning"
    return "healthy"


def evaluate_drift(reference_df: pd.DataFrame, incoming_df: pd.DataFrame) -> dict[str, Any]:
    features_report: list[dict[str, Any]] = []

    for col in NUMERIC_FEATURES:
        if col not in reference_df.columns or col not in incoming_df.columns:
            continue
        ref_vals = reference_df[col].to_numpy(dtype=float)
        inc_vals = incoming_df[col].to_numpy(dtype=float)
        psi_val = compute_psi(ref_vals, inc_vals)
        ks_stat, ks_p = compute_ks_test(ref_vals, inc_vals)
        status = _psi_status(psi_val)
        features_report.append(
            {
                "feature": col,
                "type": "numeric",
                "psi": psi_val,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_p,
                "status": status,
                "ref_mean": round(float(np.mean(ref_vals)), 3),
                "incoming_mean": round(float(np.mean(inc_vals)), 3),
            }
        )

    for col in CATEGORICAL_FEATURES:
        if col not in reference_df.columns or col not in incoming_df.columns:
            continue
        psi_val = compute_categorical_psi(reference_df[col], incoming_df[col])
        status = _psi_status(psi_val)
        features_report.append(
            {
                "feature": col,
                "type": "categorical",
                "psi": psi_val,
                "ks_stat": None,
                "ks_pvalue": None,
                "status": status,
                "ref_mean": None,
                "incoming_mean": None,
            }
        )

    psi_values = [f["psi"] for f in features_report]
    overall_psi_mean = round(float(np.mean(psi_values)) if psi_values else 0.0, 4)
    drifted_count = sum(1 for f in features_report if f["status"] == "drift_detected")
    warning_count = sum(1 for f in features_report if f["status"] == "warning")

    if drifted_count > 0 or overall_psi_mean >= 0.25:
        overall_status = "drift_detected"
    elif warning_count > 0 or overall_psi_mean >= 0.10:
        overall_status = "warning"
    else:
        overall_status = "healthy"

    return {
        "reference_rows": int(len(reference_df)),
        "incoming_rows": int(len(incoming_df)),
        "overall_psi_mean": overall_psi_mean,
        "drifted_feature_count": drifted_count,
        "warning_feature_count": warning_count,
        "overall_status": overall_status,
        "retrain_recommended": bool(overall_status == "drift_detected"),
        "features": features_report,
    }


def simulate_drifted_batch(
    reference_df: pd.DataFrame,
    intensity: float = 0.7,
    n_rows: int = 400,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic incoming batch with controllable covariate drift intensity [0..1]."""
    rng = np.random.default_rng(seed)
    sample = reference_df.sample(
        n=min(n_rows, len(reference_df)), replace=len(reference_df) < n_rows, random_state=seed
    ).copy()
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0.01:
        return sample.reset_index(drop=True)

    # Shift recency upward (customers becoming staler), compress history, shift channel to Phone
    recency_shift = rng.integers(0, max(1, int(round(6 * intensity))) + 1, size=len(sample))
    sample["recency"] = np.clip(sample["recency"].to_numpy(dtype=int) + recency_shift, 1, 18)

    history_scale = max(0.35, 1.0 - 0.55 * intensity)
    sample["history"] = np.round(
        np.clip(sample["history"].to_numpy(dtype=float) * history_scale, 25.0, 1500.0), 2
    )

    flip_newbie = rng.random(len(sample)) < (0.65 * intensity)
    sample.loc[flip_newbie, "newbie"] = 1

    shift_channel = rng.random(len(sample)) < (0.75 * intensity)
    sample.loc[shift_channel, "channel"] = "Phone"

    return sample.reset_index(drop=True)
