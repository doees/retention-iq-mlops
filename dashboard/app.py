from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ab_testing import analyze_ab_test, calculate_sample_size  # noqa: E402
from src.data_loader import encode_features  # noqa: E402
from src.drift_monitor import evaluate_drift, simulate_drifted_batch  # noqa: E402
from src.train_uplift import load_or_train_bundle  # noqa: E402
from src.uplift_model import classify_quadrant, compute_uplift_shap  # noqa: E402

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8001").rstrip("/")

st.set_page_config(
    page_title="RetentionIQ — Causal Uplift & MLOps Platform",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def _local_state() -> tuple[dict[str, Any], pd.DataFrame]:
    return load_or_train_bundle()


def _call_api_get(path: str) -> dict[str, Any] | None:
    try:
        res = httpx.get(f"{API_BASE_URL}{path}", timeout=3.0)
        if res.status_code == 200:
            return res.json()
    except Exception:
        return None
    return None


def _call_api_post(path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        res = httpx.post(f"{API_BASE_URL}{path}", json=payload, timeout=6.0)
        if res.status_code == 200:
            return res.json()
    except Exception:
        return None
    return None


health_data = _call_api_get("/health")
api_online = health_data is not None

st.sidebar.title("RetentionIQ MLOps")
st.sidebar.caption("Causal Uplift • TreeSHAP • A/B Lab • Drift Monitor")
if api_online:
    st.sidebar.success(f"FastAPI Online ({API_BASE_URL})")
else:
    st.sidebar.warning("FastAPI Offline — Direct Local Python Engine Active")

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Campaign ROI & Qini Simulator",
        "2. Customer Inspector (TreeSHAP)",
        "3. A/B Testing & Experimentation Lab",
        "4. Production Drift Monitor",
    ],
)

eval_data = _call_api_get("/metrics/evaluation")
if eval_data is None:
    bundle, _ = _local_state()
    eval_data = bundle["evaluation"]

st.title("RetentionIQ — Causal Uplift & Production MLOps Platform")

if page == "1. Campaign ROI & Qini Simulator":
    champ = eval_data["champion_model"]
    learners = eval_data["learners"]
    champ_metrics = learners[champ]
    roi = champ_metrics["roi_simulation"]

    st.caption(
        f"Dataset: `{eval_data['dataset_source']}` ({eval_data['total_rows']:,} rows) • "
        f"Champion Model: **{champ}**"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Champion Qini Coef", f"{champ_metrics['qini_coefficient']:.4f}")
    c2.metric("Uplift @ Top 30%", f"{champ_metrics['uplift_at_30pct'] * 100:.2f}%")
    c3.metric(
        "Targeted Net Profit (Top 35%)",
        f"${roi['net_profit_targeted']:,.2f}",
        delta=f"Spend ${roi['promo_spend_targeted']:,.0f} vs ${roi['promo_spend_all']:,.0f} (All)",
    )
    c4.metric(
        "Targeted Campaign ROI",
        f"{roi['roi_targeted_pct']:.1f}%",
        delta=f"+{roi['roi_targeted_pct'] - roi['roi_target_all_pct']:.1f}% pts vs Target All",
    )

    col_left, col_right = st.columns([1.4, 1])

    with col_left:
        st.subheader("Qini Curve Comparison (S-Learner vs T-Learner vs X-Learner)")
        fig = go.Figure()
        colors = ["#4E9AF1", "#34D399", "#E6B980"]
        for idx, (lname, ldata) in enumerate(learners.items()):
            curve = ldata["qini_curve"]
            fig.add_trace(
                go.Scatter(
                    x=[pt["fraction"] * 100 for pt in curve],
                    y=[pt["qini_model"] for pt in curve],
                    mode="lines+markers",
                    name=f"{lname} (Qini={ldata['qini_coefficient']:.3f})",
                    line={"color": colors[idx % len(colors)], "width": 2.5},
                )
            )
        rand_curve = champ_metrics["qini_curve"]
        fig.add_trace(
            go.Scatter(
                x=[pt["fraction"] * 100 for pt in rand_curve],
                y=[pt["qini_random"] for pt in rand_curve],
                mode="lines",
                name="Random Targeting Baseline",
                line={"color": "#94A3B8", "dash": "dash"},
            )
        )
        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Targeted Population (%)",
            yaxis_title="Cumulative Incremental Visits / Conversions",
            height=410,
            margin={"l": 20, "r": 20, "t": 30, "b": 30},
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Learner Benchmark & Quadrant Mix")
        rows = []
        for lname, ldata in learners.items():
            rows.append(
                {
                    "Learner": lname,
                    "Qini": ldata["qini_coefficient"],
                    "AUUC": ldata["auuc"],
                    "AUC (T=0)": ldata["roc_auc_control"],
                    "AUC (T=1)": ldata["roc_auc_treatment"],
                    "ROI (%)": ldata["roi_simulation"]["roi_targeted_pct"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        qdist = eval_data.get("quadrant_distribution_test", {})
        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=list(qdist.keys()),
                    values=list(qdist.values()),
                    hole=0.45,
                    marker={"colors": ["#34D399", "#4E9AF1", "#F87171", "#94A3B8"]},
                )
            ]
        )
        fig_pie.update_layout(
            template="plotly_dark",
            title="Test Population Causal Quadrants",
            height=260,
            margin={"l": 10, "r": 10, "t": 40, "b": 10},
        )
        st.plotly_chart(fig_pie, use_container_width=True)

elif page == "2. Customer Inspector (TreeSHAP)":
    st.subheader("Individual Uplift Scoring & TreeSHAP Explanation")

    col_in, col_out = st.columns([1, 1.4])
    with col_in:
        recency = st.slider("Recency (Months since last purchase)", 1, 18, 4)
        history = st.number_input("Historical Spend ($)", 20.0, 2000.0, 320.0, step=20.0)
        zip_code = st.selectbox("Area / Zip Tier", ["Urban", "Surburban", "Rural"])
        channel = st.selectbox("Primary Channel", ["Web", "Multichannel", "Phone"])
        mens = st.checkbox("Purchased Men's Category", value=True)
        womens = st.checkbox("Purchased Women's Category", value=False)
        newbie = st.checkbox("New Customer (Newbie)", value=False)
        aov = st.number_input("Avg Order Value ($)", 10.0, 500.0, 65.0)
        promo_cost = st.number_input("Promo Cost ($)", 0.0, 50.0, 1.0)

        customer_payload = {
            "recency": int(recency),
            "history": float(history),
            "mens": int(mens),
            "womens": int(womens),
            "zip_code": zip_code,
            "newbie": int(newbie),
            "channel": channel,
        }

    pred_res = _call_api_post(
        "/predict-uplift",
        {
            "customer": customer_payload,
            "avg_order_value": float(aov),
            "margin_rate": 0.45,
            "promo_cost": float(promo_cost),
        },
    )
    if pred_res is None:
        bundle, _ = _local_state()
        raw_df = pd.DataFrame([customer_payload])
        X_row = encode_features(raw_df)
        p0_a, p1_a, cate_a = bundle["champion_model"].predict_outcomes(X_row)
        p0, p1, cate = float(p0_a[0]), float(p1_a[0]), float(cate_a[0])
        seg, act = classify_quadrant(p0, p1, cate)
        shap_drivers = compute_uplift_shap(
            bundle["explainer_control"], bundle["explainer_treat"], X_row, bundle["feature_names"]
        )
        pred_res = {
            "champion_model": bundle["champion_name"],
            "p_control": round(p0, 4),
            "p_treatment": round(p1, 4),
            "uplift_score": round(cate, 4),
            "segment": seg,
            "recommended_action": act,
            "expected_net_value": round(cate * (aov * 0.45) - promo_cost, 2),
            "shap_drivers": shap_drivers,
        }

    with col_out:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("P(Control)", f"{pred_res['p_control'] * 100:.1f}%")
        m2.metric("P(Treatment)", f"{pred_res['p_treatment'] * 100:.1f}%")
        m3.metric("Uplift (CATE)", f"{pred_res['uplift_score'] * 100:+.2f}%")
        m4.metric("Net Value", f"${pred_res['expected_net_value']:+.2f}")

        st.info(f"**Segment: {pred_res['segment']}** — {pred_res['recommended_action']}")

        drivers = pred_res["shap_drivers"][:8]
        fig_shap = go.Figure(
            go.Bar(
                x=[d["shap_uplift"] for d in reversed(drivers)],
                y=[f"{d['feature']} ({d['value']})" for d in reversed(drivers)],
                orientation="h",
                marker_color=[
                    "#4E9AF1" if d["shap_uplift"] >= 0 else "#F87171" for d in reversed(drivers)
                ],
            )
        )
        fig_shap.update_layout(
            template="plotly_dark",
            title="TreeSHAP Uplift Drivers (Treatment - Control Log-Odds)",
            xaxis_title="SHAP Uplift Contribution",
            height=360,
            margin={"l": 10, "r": 20, "t": 45, "b": 25},
        )
        st.plotly_chart(fig_shap, use_container_width=True)

elif page == "3. A/B Testing & Experimentation Lab":
    st.subheader("Experiment Power Calculator & Statistical Analyzer")
    tab_calc, tab_analyze = st.tabs(["Sample Size Calculator", "Analyze Experiment + SRM Check"])

    with tab_calc:
        c1, c2, c3, c4 = st.columns(4)
        base_r = c1.number_input("Baseline Conversion Rate", 0.01, 0.90, 0.12, step=0.01)
        mde = c2.number_input("Min Detectable Relative Lift", 0.02, 1.00, 0.15, step=0.01)
        alpha_c = c3.selectbox("Alpha (Significance)", [0.05, 0.01, 0.10], index=0)
        power_c = c4.selectbox("Target Power", [0.80, 0.85, 0.90], index=0)

        ss_res = _call_api_post(
            "/ab-test/sample-size",
            {"baseline_rate": base_r, "mde_relative": mde, "alpha": alpha_c, "power": power_c},
        )
        if ss_res is None:
            ss_res = calculate_sample_size(base_r, mde, alpha_c, power_c)

        s1, s2, s3 = st.columns(3)
        s1.metric("Target Rate (Treatment)", f"{ss_res['target_rate'] * 100:.2f}%")
        s2.metric("Required / Variant", f"{ss_res['sample_size_per_variant']:,}")
        s3.metric("Total Sample Size", f"{ss_res['total_sample_size']:,}")

    with tab_analyze:
        a1, a2, a3, a4 = st.columns(4)
        n_c = int(a1.number_input("Control Users (N0)", 100, 1_000_000, 5000, step=100))
        conv_c = int(a2.number_input("Control Conversions", 0, n_c, 600, step=10))
        n_t = int(a3.number_input("Treatment Users (N1)", 100, 1_000_000, 5020, step=100))
        conv_t = int(a4.number_input("Treatment Conversions", 0, n_t, 760, step=10))

        ab_res = _call_api_post(
            "/ab-test/analyze",
            {
                "n_control": n_c,
                "conversions_control": conv_c,
                "n_treatment": n_t,
                "conversions_treatment": conv_t,
            },
        )
        if ab_res is None:
            ab_res = analyze_ab_test(n_c, conv_c, n_t, conv_t)

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Verdict", ab_res["verdict"])
        r2.metric("Relative Lift", f"{ab_res['relative_lift_pct']:+.2f}%")
        r3.metric("p-value", f"{ab_res['p_value']:.6f}")
        r4.metric("SRM Check", ab_res["srm"]["status"])

        if ab_res["verdict"] == "SHIP":
            st.success(ab_res["recommendation"])
        else:
            st.warning(ab_res["recommendation"])

elif page == "4. Production Drift Monitor":
    st.subheader("PSI & Kolmogorov-Smirnov Data Drift Monitor")
    intensity = st.slider(
        "Simulate Incoming Production Drift Intensity (0.0 = Healthy, 0.8 = Severe Drift)",
        0.0,
        1.0,
        0.0,
        step=0.1,
    )
    n_rows = st.slider("Incoming Batch Size", 100, 1000, 400, step=50)

    drift_res = _call_api_post(
        "/monitor/drift",
        {"simulate_intensity": float(intensity), "n_rows": int(n_rows)},
    )
    if drift_res is None:
        _, baseline_df = _local_state()
        inc_df = simulate_drifted_batch(baseline_df, intensity=float(intensity), n_rows=int(n_rows))
        drift_res = evaluate_drift(baseline_df, inc_df)

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Overall Status", drift_res["overall_status"].upper())
    d2.metric("Mean PSI", f"{drift_res['overall_psi_mean']:.4f}")
    d3.metric("Drifted Features", str(drift_res["drifted_feature_count"]))
    d4.metric("Retrain Trigger", "YES" if drift_res["retrain_recommended"] else "NO")

    feat_df = pd.DataFrame(drift_res["features"])
    fig_psi = go.Figure(
        go.Bar(
            x=feat_df["feature"],
            y=feat_df["psi"],
            marker_color=[
                "#F87171"
                if st_val == "drift_detected"
                else ("#E6B980" if st_val == "warning" else "#34D399")
                for st_val in feat_df["status"]
            ],
        )
    )
    fig_psi.add_hline(y=0.10, line_dash="dash", line_color="#E6B980", annotation_text="Warning (0.10)")
    fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#F87171", annotation_text="Drift (0.25)")
    fig_psi.update_layout(
        template="plotly_dark",
        title="Population Stability Index (PSI) per Feature",
        yaxis_title="PSI",
        height=360,
    )
    st.plotly_chart(fig_psi, use_container_width=True)
    st.dataframe(feat_df, use_container_width=True, hide_index=True)
