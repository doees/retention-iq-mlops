from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier, XGBRegressor


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x)))


def _normalize_shap_1d(raw_shap: Any) -> np.ndarray:
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        arr = arr[0, :, 1 if arr.shape[2] > 1 else 0]
    elif arr.ndim == 2:
        arr = arr[0]
    return arr.reshape(-1)


class SLearnerUplift:
    """Single-model Causal Uplift learner: XGBClassifier([X, treatment])."""

    def __init__(self, random_state: int = 42) -> None:
        self.model = XGBClassifier(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
        )
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, treatment: np.ndarray, y: np.ndarray) -> SLearnerUplift:
        self.feature_names = list(X.columns)
        X_aug = X.copy()
        X_aug["__treatment__"] = np.asarray(treatment, dtype=float)
        self.model.fit(X_aug, y)
        return self

    def predict_outcomes(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X0 = X[self.feature_names].copy()
        X0["__treatment__"] = 0.0
        X1 = X[self.feature_names].copy()
        X1["__treatment__"] = 1.0
        p0 = self.model.predict_proba(X0)[:, 1]
        p1 = self.model.predict_proba(X1)[:, 1]
        return p0, p1, p1 - p0


class TLearnerUplift:
    """Two-model Causal Uplift learner: separate XGBClassifier for T=0 and T=1."""

    def __init__(self, random_state: int = 42) -> None:
        self.model_control = XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
        )
        self.model_treat = XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state + 1,
        )
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, treatment: np.ndarray, y: np.ndarray) -> TLearnerUplift:
        self.feature_names = list(X.columns)
        t_arr = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=int)
        self.model_control.fit(X[t_arr == 0], y_arr[t_arr == 0])
        self.model_treat.fit(X[t_arr == 1], y_arr[t_arr == 1])
        return self

    def predict_outcomes(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_ordered = X[self.feature_names]
        p0 = self.model_control.predict_proba(X_ordered)[:, 1]
        p1 = self.model_treat.predict_proba(X_ordered)[:, 1]
        return p0, p1, p1 - p0


class XLearnerUplift:
    """
    X-Learner (Kunzel et al., PNAS 2019):
    Stage 1: Outcome models mu0, mu1.
    Stage 2: Imputed treatment effects D1 = Y1 - mu0(X1), D0 = mu1(X0) - Y0 fitted by XGBRegressor.
    Stage 3: Propensity-weighted CATE tau(x) = e(x)*tau0(x) + (1-e(x))*tau1(x).
    """

    def __init__(self, random_state: int = 42) -> None:
        self.model_control = XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
        )
        self.model_treat = XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state + 1,
        )
        self.tau_control = XGBRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state + 2,
        )
        self.tau_treat = XGBRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state + 3,
        )
        self.propensity_model = LogisticRegression(max_iter=500, random_state=random_state)
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, treatment: np.ndarray, y: np.ndarray) -> XLearnerUplift:
        self.feature_names = list(X.columns)
        t_arr = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=float)

        X_ctrl = X[t_arr == 0]
        y_ctrl = y_arr[t_arr == 0]
        X_treat = X[t_arr == 1]
        y_treat = y_arr[t_arr == 1]

        self.model_control.fit(X_ctrl, y_ctrl.astype(int))
        self.model_treat.fit(X_treat, y_treat.astype(int))

        d_treat = y_treat - self.model_control.predict_proba(X_treat)[:, 1]
        d_ctrl = self.model_treat.predict_proba(X_ctrl)[:, 1] - y_ctrl

        self.tau_treat.fit(X_treat, d_treat)
        self.tau_control.fit(X_ctrl, d_ctrl)
        self.propensity_model.fit(X, t_arr)
        return self

    def predict_outcomes(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_ordered = X[self.feature_names]
        p0 = self.model_control.predict_proba(X_ordered)[:, 1]
        p1 = self.model_treat.predict_proba(X_ordered)[:, 1]
        e = np.clip(self.propensity_model.predict_proba(X_ordered)[:, 1], 0.05, 0.95)
        tau0 = self.tau_control.predict(X_ordered)
        tau1 = self.tau_treat.predict(X_ordered)
        cate = e * tau0 + (1.0 - e) * tau1
        return p0, p1, cate


def compute_qini_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    n_points: int = 25,
) -> dict[str, Any]:
    """Compute Radcliffe Qini curve, Qini coefficient, AUUC, and uplift at top 30%."""
    y_arr = np.asarray(y_true, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    u_arr = np.asarray(uplift_scores, dtype=float)

    order = np.argsort(-u_arr, kind="mergesort")
    y_sorted = y_arr[order]
    t_sorted = t_arr[order]

    n_total = len(y_sorted)
    cum_nt = np.cumsum(t_sorted == 1)
    cum_nc = np.cumsum(t_sorted == 0)
    cum_yt = np.cumsum(y_sorted * (t_sorted == 1))
    cum_yc = np.cumsum(y_sorted * (t_sorted == 0))

    total_gain = float(cum_yt[-1] - cum_yc[-1] * (cum_nt[-1] / max(1, cum_nc[-1])))

    indices = np.unique(np.linspace(0, n_total - 1, n_points, dtype=int))
    fractions: list[float] = [0.0]
    qini_model: list[float] = [0.0]
    qini_random: list[float] = [0.0]

    for idx in indices:
        frac = float((idx + 1) / n_total)
        nt = float(cum_nt[idx])
        nc = float(cum_nc[idx])
        yt = float(cum_yt[idx])
        yc = float(cum_yc[idx])
        gain = yt - (yc * (nt / nc) if nc > 0 else 0.0)
        fractions.append(round(frac, 4))
        qini_model.append(round(gain, 2))
        qini_random.append(round(frac * total_gain, 2))

    frac_np = np.asarray(fractions, dtype=float)
    qm_np = np.asarray(qini_model, dtype=float)
    qr_np = np.asarray(qini_random, dtype=float)

    area_model = _trapz(qm_np, frac_np)
    area_random = _trapz(qr_np, frac_np)
    # Normalize Qini coefficient by scale of total population gains
    norm_scale = max(1.0, abs(total_gain))
    qini_coef = (area_model - area_random) / norm_scale
    auuc = area_model / norm_scale

    # Incremental uplift rate at top 30%
    k30 = max(1, int(0.30 * n_total))
    nt30 = max(1.0, float(cum_nt[k30 - 1]))
    nc30 = max(1.0, float(cum_nc[k30 - 1]))
    uplift_30 = float(cum_yt[k30 - 1] / nt30 - cum_yc[k30 - 1] / nc30)

    return {
        "curve": [
            {"fraction": f, "qini_model": qm, "qini_random": qr}
            for f, qm, qr in zip(fractions, qini_model, qini_random)
        ],
        "qini_coefficient": round(float(qini_coef), 4),
        "auuc": round(float(auuc), 4),
        "uplift_at_30pct": round(float(uplift_30), 4),
        "total_incremental_visits": round(total_gain, 2),
    }


def simulate_campaign_roi(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    avg_order_value: float = 65.0,
    margin_rate: float = 0.45,
    promo_cost: float = 1.0,
    top_k_fraction: float = 0.35,
) -> dict[str, Any]:
    """Compare simulated net incremental profit: Top-K Uplift Targeting vs Target All vs Random K%."""
    y_arr = np.asarray(y_true, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    u_arr = np.asarray(uplift_scores, dtype=float)
    n_total = len(y_arr)
    gross_margin = avg_order_value * margin_rate

    def _net_profit_on_subset(mask: np.ndarray) -> float:
        sub_y = y_arr[mask]
        sub_t = t_arr[mask]
        nt = max(1, int(np.sum(sub_t == 1)))
        nc = max(1, int(np.sum(sub_t == 0)))
        rate_t = float(np.sum(sub_y[sub_t == 1])) / nt
        rate_c = float(np.sum(sub_y[sub_t == 0])) / nc
        inc_conversions = (rate_t - rate_c) * len(sub_y)
        return inc_conversions * gross_margin - len(sub_y) * promo_cost

    order = np.argsort(-u_arr, kind="mergesort")
    k = max(10, int(round(top_k_fraction * n_total)))
    top_mask = np.zeros(n_total, dtype=bool)
    top_mask[order[:k]] = True

    all_mask = np.ones(n_total, dtype=bool)

    rng = np.random.default_rng(7)
    rand_idx = rng.choice(n_total, size=k, replace=False)
    rand_mask = np.zeros(n_total, dtype=bool)
    rand_mask[rand_idx] = True

    profit_targeted = _net_profit_on_subset(top_mask)
    profit_all = _net_profit_on_subset(all_mask)
    profit_random = _net_profit_on_subset(rand_mask)

    spend_targeted = k * promo_cost
    spend_all = n_total * promo_cost
    roi_targeted = (profit_targeted / max(1.0, spend_targeted)) * 100.0
    roi_all = (profit_all / max(1.0, spend_all)) * 100.0

    return {
        "population_size": int(n_total),
        "targeted_size": int(k),
        "top_k_fraction": round(top_k_fraction, 2),
        "net_profit_targeted": round(profit_targeted, 2),
        "net_profit_target_all": round(profit_all, 2),
        "net_profit_random_k": round(profit_random, 2),
        "promo_spend_targeted": round(spend_targeted, 2),
        "promo_spend_all": round(spend_all, 2),
        "roi_targeted_pct": round(roi_targeted, 1),
        "roi_target_all_pct": round(roi_all, 1),
        "profit_improvement_vs_all": round(profit_targeted - profit_all, 2),
    }


def classify_quadrant(p_control: float, p_treatment: float, cate: float) -> tuple[str, str]:
    if cate >= 0.035:
        if p_control >= 0.35:
            return (
                "Sure Thing",
                "Tetap konversi tinggi tanpa promo — hemat budget, kirim reminder ringan saja.",
            )
        return (
            "Persuadable",
            "Target Utama Promo: intervensi memberi kenaikan peluang konversi tertinggi.",
        )
    if cate <= -0.02:
        return (
            "Sleeping Dog",
            "Jangan kirim promo agresif: berisiko menurunkan minat atau memicu unsubscribe.",
        )
    if p_control >= 0.30:
        return (
            "Sure Thing",
            "Pelanggan loyal berpeluang tinggi konversi alami — tidak perlu diskon.",
        )
    return (
        "Lost Cause",
        "Dampak promo sangat kecil; alihkan anggaran ke segmen Persuadables.",
    )


def compute_uplift_shap(
    explainer_control: shap.TreeExplainer,
    explainer_treat: shap.TreeExplainer,
    x_row_df: pd.DataFrame,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    phi_ctrl = _normalize_shap_1d(explainer_control.shap_values(x_row_df))
    phi_treat = _normalize_shap_1d(explainer_treat.shap_values(x_row_df))
    phi_uplift = phi_treat - phi_ctrl

    drivers: list[dict[str, Any]] = []
    for idx, feat in enumerate(feature_names):
        val = float(x_row_df.iloc[0][feat])
        u_shap = float(phi_uplift[idx])
        direction = "positive" if u_shap > 0.01 else ("negative" if u_shap < -0.01 else "neutral")
        drivers.append(
            {
                "feature": feat,
                "value": round(val, 4),
                "shap_uplift": round(u_shap, 4),
                "shap_treatment": round(float(phi_treat[idx]), 4),
                "shap_control": round(float(phi_ctrl[idx]), 4),
                "direction": direction,
            }
        )
    drivers.sort(key=lambda d: abs(d["shap_uplift"]), reverse=True)
    return drivers
