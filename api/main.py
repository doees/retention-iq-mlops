from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ABTestAnalyzeRequest,
    BatchPredictItemOut,
    BatchPredictRequest,
    BatchPredictResponse,
    DriftMonitorRequest,
    PredictUpliftRequest,
    PredictUpliftResponse,
    SampleSizeRequest,
)
from src.ab_testing import analyze_ab_test, calculate_sample_size
from src.data_loader import encode_features
from src.drift_monitor import evaluate_drift, simulate_drifted_batch
from src.train_uplift import load_or_train_bundle, train_and_evaluate
from src.uplift_model import classify_quadrant, compute_uplift_shap

APP_STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bundle, baseline_df = load_or_train_bundle()
    APP_STATE["bundle"] = bundle
    APP_STATE["baseline_df"] = baseline_df
    yield


app = FastAPI(
    title="RetentionIQ — Causal Uplift & MLOps API",
    description=(
        "Production FastAPI microservice for Causal Uplift scoring (S/T/X-Learner), "
        "TreeSHAP drivers, A/B testing analysis, and PSI/KS-Test data drift monitoring."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_state() -> tuple[dict[str, Any], pd.DataFrame]:
    if "bundle" not in APP_STATE or "baseline_df" not in APP_STATE:
        bundle, baseline_df = load_or_train_bundle()
        APP_STATE["bundle"] = bundle
        APP_STATE["baseline_df"] = baseline_df
    return APP_STATE["bundle"], APP_STATE["baseline_df"]


@app.get("/health")
def health() -> dict[str, Any]:
    bundle, baseline_df = _get_state()
    eval_data = bundle["evaluation"]
    champ = eval_data["champion_model"]
    return {
        "status": "ok",
        "champion_model": champ,
        "dataset_source": eval_data["dataset_source"],
        "reference_rows": int(len(baseline_df)),
        "qini_coefficient": eval_data["learners"][champ]["qini_coefficient"],
    }


@app.get("/metrics/evaluation")
def get_evaluation_metrics() -> dict[str, Any]:
    bundle, _ = _get_state()
    return bundle["evaluation"]


@app.post("/retrain")
def retrain_pipeline() -> dict[str, Any]:
    bundle = train_and_evaluate(force_retrain=True, prefer_download=True)
    _, baseline_df = load_or_train_bundle()
    APP_STATE["bundle"] = bundle
    APP_STATE["baseline_df"] = baseline_df
    return {"status": "retrained", "champion_model": bundle["evaluation"]["champion_model"]}


@app.post("/predict-uplift", response_model=PredictUpliftResponse)
def predict_uplift(req: PredictUpliftRequest) -> PredictUpliftResponse:
    bundle, _ = _get_state()
    raw_df = pd.DataFrame([req.customer.model_dump()])
    X_row = encode_features(raw_df)

    p0_arr, p1_arr, cate_arr = bundle["champion_model"].predict_outcomes(X_row)
    p0 = float(p0_arr[0])
    p1 = float(p1_arr[0])
    cate = float(cate_arr[0])

    segment, action = classify_quadrant(p0, p1, cate)
    expected_net = cate * (req.avg_order_value * req.margin_rate) - req.promo_cost

    shap_drivers = compute_uplift_shap(
        bundle["explainer_control"],
        bundle["explainer_treat"],
        X_row,
        bundle["feature_names"],
    )

    return PredictUpliftResponse(
        champion_model=bundle["champion_name"],
        p_control=round(p0, 4),
        p_treatment=round(p1, 4),
        uplift_score=round(cate, 4),
        segment=segment,  # type: ignore[arg-type]
        recommended_action=action,
        expected_net_value=round(expected_net, 2),
        shap_drivers=shap_drivers,
    )


@app.post("/predict-batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    bundle, _ = _get_state()
    raw_df = pd.DataFrame([c.model_dump() for c in req.customers])
    X_batch = encode_features(raw_df)

    p0_arr, p1_arr, cate_arr = bundle["champion_model"].predict_outcomes(X_batch)
    gross_margin = req.avg_order_value * req.margin_rate

    items: list[BatchPredictItemOut] = []
    persuadable_cnt = 0
    net_targeted = 0.0
    net_all = 0.0

    for idx in range(len(raw_df)):
        p0 = float(p0_arr[idx])
        p1 = float(p1_arr[idx])
        cate = float(cate_arr[idx])
        segment, _ = classify_quadrant(p0, p1, cate)
        net_val = cate * gross_margin - req.promo_cost
        net_all += net_val
        if segment == "Persuadable":
            persuadable_cnt += 1
        if net_val > 0:
            net_targeted += net_val
        items.append(
            BatchPredictItemOut(
                index=idx,
                p_control=round(p0, 4),
                p_treatment=round(p1, 4),
                uplift_score=round(cate, 4),
                segment=segment,
                expected_net_value=round(net_val, 2),
            )
        )

    return BatchPredictResponse(
        count=len(items),
        persuadable_count=persuadable_cnt,
        total_expected_net_targeted=round(net_targeted, 2),
        total_expected_net_all=round(net_all, 2),
        predictions=items,
    )


@app.post("/ab-test/analyze")
def ab_test_analyze(req: ABTestAnalyzeRequest) -> dict[str, Any]:
    try:
        return analyze_ab_test(
            n_control=req.n_control,
            conversions_control=req.conversions_control,
            n_treatment=req.n_treatment,
            conversions_treatment=req.conversions_treatment,
            avg_order_value=req.avg_order_value,
            margin_rate=req.margin_rate,
            promo_cost=req.promo_cost,
            alpha=req.alpha,
            expected_treatment_ratio=req.expected_treatment_ratio,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/ab-test/sample-size")
def ab_test_sample_size(req: SampleSizeRequest) -> dict[str, Any]:
    try:
        return calculate_sample_size(
            baseline_rate=req.baseline_rate,
            mde_relative=req.mde_relative,
            alpha=req.alpha,
            power=req.power,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/monitor/drift")
def monitor_drift(req: DriftMonitorRequest) -> dict[str, Any]:
    _, baseline_df = _get_state()
    if req.records and len(req.records) > 0:
        incoming_df = pd.DataFrame([r.model_dump() for r in req.records])
    else:
        incoming_df = simulate_drifted_batch(
            baseline_df, intensity=req.simulate_intensity, n_rows=req.n_rows
        )
    return evaluate_drift(baseline_df, incoming_df)
