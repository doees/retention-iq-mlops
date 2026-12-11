from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data_loader import (
    MODEL_FEATURES,
    RAW_FEATURE_COLUMNS,
    encode_features,
    load_or_build_dataset,
)
from src.uplift_model import (
    SLearnerUplift,
    TLearnerUplift,
    XLearnerUplift,
    compute_qini_curve,
    simulate_campaign_roi,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_PATH = BASE_DIR / "artifacts" / "retention_iq_bundle.joblib"
BASELINE_PATH = BASE_DIR / "artifacts" / "reference_baseline.csv"
EVAL_JSON_PATH = BASE_DIR / "outputs" / "model_evaluation.json"


def train_and_evaluate(force_retrain: bool = True, prefer_download: bool = True) -> dict[str, Any]:
    if ARTIFACT_PATH.exists() and not force_retrain:
        return joblib.load(ARTIFACT_PATH)

    df, dataset_source = load_or_build_dataset(DATA_DIR, prefer_download=prefer_download)
    X_all = encode_features(df)
    t_all = df["treatment"].to_numpy(dtype=int)
    y_all = df["outcome"].to_numpy(dtype=int)

    strata = (t_all * 2 + y_all).astype(int)
    idx_train, idx_test = train_test_split(
        np.arange(len(df)),
        test_size=0.25,
        stratify=strata,
        random_state=42,
    )

    X_train = X_all.iloc[idx_train].reset_index(drop=True)
    t_train = t_all[idx_train]
    y_train = y_all[idx_train]

    X_test = X_all.iloc[idx_test].reset_index(drop=True)
    t_test = t_all[idx_test]
    y_test = y_all[idx_test]

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("RetentionIQ-Uplift-Experiments")

    learners: dict[str, Any] = {
        "S-Learner (XGBoost)": SLearnerUplift(random_state=42),
        "T-Learner (XGBoost)": TLearnerUplift(random_state=42),
        "X-Learner (XGBoost + Propensity)": XLearnerUplift(random_state=42),
    }

    learner_results: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any] = {}

    for name, learner in learners.items():
        with mlflow.start_run(run_name=name):
            learner.fit(X_train, t_train, y_train)
            p0_test, p1_test, cate_test = learner.predict_outcomes(X_test)

            qini_info = compute_qini_curve(y_test, t_test, cate_test)
            roi_info = simulate_campaign_roi(y_test, t_test, cate_test)

            ctrl_mask = t_test == 0
            treat_mask = t_test == 1
            auc_ctrl = float(roc_auc_score(y_test[ctrl_mask], p0_test[ctrl_mask]))
            auc_treat = float(roc_auc_score(y_test[treat_mask], p1_test[treat_mask]))
            brier_ctrl = float(brier_score_loss(y_test[ctrl_mask], p0_test[ctrl_mask]))
            brier_treat = float(brier_score_loss(y_test[treat_mask], p1_test[treat_mask]))

            mlflow.log_params(
                {
                    "learner": name,
                    "dataset_source": dataset_source,
                    "train_rows": int(len(X_train)),
                    "test_rows": int(len(X_test)),
                    "n_features": len(MODEL_FEATURES),
                }
            )
            mlflow.log_metrics(
                {
                    "qini_coefficient": qini_info["qini_coefficient"],
                    "auuc": qini_info["auuc"],
                    "uplift_at_30pct": qini_info["uplift_at_30pct"],
                    "roc_auc_control": round(auc_ctrl, 4),
                    "roc_auc_treatment": round(auc_treat, 4),
                    "brier_avg": round(0.5 * (brier_ctrl + brier_treat), 4),
                    "roi_targeted_pct": roi_info["roi_targeted_pct"],
                    "profit_improvement_vs_all": roi_info["profit_improvement_vs_all"],
                }
            )

            trained_models[name] = learner
            learner_results[name] = {
                "qini_coefficient": qini_info["qini_coefficient"],
                "auuc": qini_info["auuc"],
                "uplift_at_30pct": qini_info["uplift_at_30pct"],
                "roc_auc_control": round(auc_ctrl, 4),
                "roc_auc_treatment": round(auc_treat, 4),
                "brier_avg": round(0.5 * (brier_ctrl + brier_treat), 4),
                "qini_curve": qini_info["curve"],
                "roi_simulation": roi_info,
            }

    # Select champion model by highest Qini coefficient (tie-break: X-Learner / T-Learner)
    champion_name = max(
        learner_results.keys(),
        key=lambda k: (
            learner_results[k]["qini_coefficient"],
            1 if "X-Learner" in k or "T-Learner" in k else 0,
        ),
    )
    champion_model = trained_models[champion_name]

    # Always attach T-Learner's dedicated treatment & control XGBoost explainers for exact TreeSHAP
    t_learner: TLearnerUplift = trained_models["T-Learner (XGBoost)"]
    explainer_control = shap.TreeExplainer(t_learner.model_control)
    explainer_treat = shap.TreeExplainer(t_learner.model_treat)

    # Compute quadrant distribution on test split using champion
    p0_champ, p1_champ, cate_champ = champion_model.predict_outcomes(X_test)
    quadrant_counts = {
        "Persuadable": int(np.sum((cate_champ >= 0.035) & (p0_champ < 0.35))),
        "Sure Thing": int(np.sum(((cate_champ >= 0.035) & (p0_champ >= 0.35)) | ((cate_champ > -0.02) & (cate_champ < 0.035) & (p0_champ >= 0.30)))),
        "Sleeping Dog": int(np.sum(cate_champ <= -0.02)),
    }
    quadrant_counts["Lost Cause"] = max(
        0,
        len(X_test)
        - quadrant_counts["Persuadable"]
        - quadrant_counts["Sure Thing"]
        - quadrant_counts["Sleeping Dog"],
    )

    evaluation_summary = {
        "dataset_source": dataset_source,
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "champion_model": champion_name,
        "quadrant_distribution_test": quadrant_counts,
        "learners": learner_results,
    }

    bundle: dict[str, Any] = {
        "champion_name": champion_name,
        "champion_model": champion_model,
        "t_learner": t_learner,
        "explainer_control": explainer_control,
        "explainer_treat": explainer_treat,
        "feature_names": MODEL_FEATURES,
        "evaluation": evaluation_summary,
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(bundle, ARTIFACT_PATH)
    baseline_df = df.iloc[idx_test][RAW_FEATURE_COLUMNS].head(1500).reset_index(drop=True)
    baseline_df.to_csv(BASELINE_PATH, index=False)
    EVAL_JSON_PATH.write_text(json.dumps(evaluation_summary, indent=2), encoding="utf-8")

    return bundle


def load_or_train_bundle() -> tuple[dict[str, Any], pd.DataFrame]:
    if not ARTIFACT_PATH.exists() or not BASELINE_PATH.exists():
        bundle = train_and_evaluate(force_retrain=True, prefer_download=True)
    else:
        bundle = joblib.load(ARTIFACT_PATH)
    baseline_df = pd.read_csv(BASELINE_PATH)
    return bundle, baseline_df


if __name__ == "__main__":
    bundle = train_and_evaluate(force_retrain=True, prefer_download=True)
    summary = {k: v for k, v in bundle["evaluation"].items() if k != "learners"}
    summary["learner_metrics"] = {
        name: {mk: mv for mk, mv in vals.items() if mk != "qini_curve"}
        for name, vals in bundle["evaluation"]["learners"].items()
    }
    print(json.dumps(summary, indent=2))
