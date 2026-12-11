from __future__ import annotations

import io
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

HILLSTROM_URL = (
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_"
    "DataMiningChallenge_2008.03.20.csv"
)

NUMERIC_FEATURES: list[str] = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL_FEATURES: list[str] = ["zip_code", "channel"]
RAW_FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ZIP_CATEGORIES: tuple[str, ...] = ("Urban", "Surburban", "Rural")
CHANNEL_CATEGORIES: tuple[str, ...] = ("Phone", "Web", "Multichannel")

MODEL_FEATURES: list[str] = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "zip_Urban",
    "zip_Surburban",
    "zip_Rural",
    "channel_Phone",
    "channel_Web",
    "channel_Multichannel",
]


def _generate_synthetic_hillstrom_rct(n_rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a statistically rich randomized controlled trial (RCT) dataset matching
    the Hillstrom E-Mail Analytics schema with heterogeneous treatment effects across
    Persuadables, Sure Things, Lost Causes, and Sleeping Dogs.
    """
    rng = np.random.default_rng(seed)
    recency = rng.integers(1, 13, size=n_rows)
    history = np.round(np.clip(rng.gamma(2.2, 130.0, size=n_rows) + 25.0, 29.99, 1500.0), 2)
    mens = rng.binomial(1, 0.54, size=n_rows)
    womens = rng.binomial(1, 0.55, size=n_rows)
    # Ensure at least one preference most of the time
    both_zero = (mens == 0) & (womens == 0)
    womens[both_zero] = 1
    newbie = rng.binomial(1, 0.50, size=n_rows)
    zip_code = rng.choice(ZIP_CATEGORIES, size=n_rows, p=[0.42, 0.43, 0.15])
    channel = rng.choice(CHANNEL_CATEGORIES, size=n_rows, p=[0.44, 0.44, 0.12])

    # Randomized 50/50 treatment assignment (unconfounded RCT)
    treatment = rng.binomial(1, 0.50, size=n_rows)

    # Baseline visit probability (control group)
    baseline_logit = (
        -2.25
        - 0.085 * (recency - 5.0)
        + 0.0022 * np.minimum(history, 900.0)
        + 0.28 * (channel == "Multichannel").astype(float)
        + 0.18 * (mens & womens).astype(float)
        - 0.35 * newbie
        + 0.10 * (zip_code == "Urban").astype(float)
    )

    # Heterogeneous treatment effect (CATE):
    # - Persuadable: mid/recent buyers (recency 2..7), mid-high spend, Web/Multichannel, not burnt-out
    # - Sleeping Dog: very high recency inactive newbies on Phone who churn/ignore when spammed
    # - Sure Thing: recency 1, high history, multichannel (already high p0, modest lift)
    tau_logit = (
        0.52
        + 0.55 * ((recency >= 2) & (recency <= 7)).astype(float)
        + 0.48 * ((history >= 180.0) & (history <= 750.0)).astype(float)
        + 0.35 * (channel == "Web").astype(float)
        + 0.28 * (channel == "Multichannel").astype(float)
        - 0.55 * ((recency >= 10) & (newbie == 1)).astype(float)
        - 0.45 * ((history < 75.0) & (channel == "Phone")).astype(float)
    )

    total_logit = baseline_logit + treatment * tau_logit
    visit_prob = 1.0 / (1.0 + np.exp(-total_logit))
    outcome = rng.binomial(1, visit_prob)

    return pd.DataFrame(
        {
            "recency": recency.astype(int),
            "history": history.astype(float),
            "mens": mens.astype(int),
            "womens": womens.astype(int),
            "zip_code": zip_code.astype(str),
            "newbie": newbie.astype(int),
            "channel": channel.astype(str),
            "treatment": treatment.astype(int),
            "outcome": outcome.astype(int),
        }
    )


def load_or_build_dataset(
    data_dir: Path, prefer_download: bool = True
) -> tuple[pd.DataFrame, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "retention_rct.csv"
    meta_path = data_dir / "dataset_source.txt"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        source = (
            meta_path.read_text(encoding="utf-8").strip()
            if meta_path.exists()
            else "cached-retention-rct"
        )
        return df, source

    if prefer_download:
        try:
            with httpx.Client(timeout=10.0, follow_redirects=True) as client:
                res = client.get(HILLSTROM_URL)
                if res.status_code == 200 and "recency" in res.text[:250].lower():
                    raw_df = pd.read_csv(io.StringIO(res.text))
                    df = pd.DataFrame(
                        {
                            "recency": raw_df["recency"].astype(int),
                            "history": raw_df["history"].astype(float),
                            "mens": raw_df["mens"].astype(int),
                            "womens": raw_df["womens"].astype(int),
                            "zip_code": raw_df["zip_code"].astype(str),
                            "newbie": raw_df["newbie"].astype(int),
                            "channel": raw_df["channel"].astype(str),
                            "treatment": (raw_df["segment"] != "No E-Mail").astype(int),
                            "outcome": raw_df["visit"].astype(int),
                        }
                    )
                    df.to_csv(csv_path, index=False)
                    source = "hillstrom-minethatdata-rct"
                    meta_path.write_text(source, encoding="utf-8")
                    return df, source
        except Exception:
            pass

    df = _generate_synthetic_hillstrom_rct(n_rows=12000, seed=42)
    df.to_csv(csv_path, index=False)
    source = "synthetic-hillstrom-rct-12k"
    meta_path.write_text(source, encoding="utf-8")
    return df, source


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic feature encoding aligned with MODEL_FEATURES."""
    encoded = pd.DataFrame(index=df.index)
    for col in NUMERIC_FEATURES:
        encoded[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)

    zip_series = df["zip_code"].astype(str)
    for cat in ZIP_CATEGORIES:
        encoded[f"zip_{cat}"] = (zip_series == cat).astype(float)

    chan_series = df["channel"].astype(str)
    for cat in CHANNEL_CATEGORIES:
        encoded[f"channel_{cat}"] = (chan_series == cat).astype(float)

    return encoded[MODEL_FEATURES]
