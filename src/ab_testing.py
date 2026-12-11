from __future__ import annotations

import math
from typing import Any

from scipy import stats


def check_srm(
    n_control: int,
    n_treatment: int,
    expected_treatment_ratio: float = 0.5,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Sample Ratio Mismatch (SRM) Chi-square goodness-of-fit test."""
    total = n_control + n_treatment
    if total <= 0:
        raise ValueError("Total sample size must be positive.")
    expected_treat = total * expected_treatment_ratio
    expected_ctrl = total * (1.0 - expected_treatment_ratio)
    chi2_stat, p_val = stats.chisquare(
        f_obs=[n_control, n_treatment],
        f_exp=[expected_ctrl, expected_treat],
    )
    observed_ratio = n_treatment / total
    srm_detected = bool(p_val < alpha)
    return {
        "srm_detected": srm_detected,
        "p_value": round(float(p_val), 6),
        "chi2_stat": round(float(chi2_stat), 4),
        "observed_treatment_ratio": round(float(observed_ratio), 4),
        "expected_treatment_ratio": expected_treatment_ratio,
        "status": "FAILED (Sample Ratio Mismatch)" if srm_detected else "PASSED",
    }


def calculate_sample_size(
    baseline_rate: float,
    mde_relative: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Analytical two-proportion sample size calculator per variant and total."""
    if not (0.001 <= baseline_rate <= 0.99):
        raise ValueError("baseline_rate must be between 0.001 and 0.99.")
    if mde_relative <= 0:
        raise ValueError("mde_relative must be > 0.")

    p1 = baseline_rate
    p2 = min(0.999, baseline_rate * (1.0 + mde_relative))
    delta = abs(p2 - p1)
    if delta <= 1e-9:
        raise ValueError("Effect size too small.")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    p_bar = 0.5 * (p1 + p2)

    numerator = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    n_per_variant = int(math.ceil(numerator / (delta**2)))

    return {
        "baseline_rate": round(p1, 4),
        "target_rate": round(p2, 4),
        "mde_relative": round(mde_relative, 4),
        "alpha": alpha,
        "power": power,
        "sample_size_per_variant": n_per_variant,
        "total_sample_size": n_per_variant * 2,
    }


def analyze_ab_test(
    n_control: int,
    conversions_control: int,
    n_treatment: int,
    conversions_treatment: int,
    avg_order_value: float = 65.0,
    margin_rate: float = 0.45,
    promo_cost: float = 1.0,
    alpha: float = 0.05,
    expected_treatment_ratio: float = 0.5,
) -> dict[str, Any]:
    if n_control <= 0 or n_treatment <= 0:
        raise ValueError("Variant sample sizes must be > 0.")
    if conversions_control < 0 or conversions_control > n_control:
        raise ValueError("conversions_control out of bounds.")
    if conversions_treatment < 0 or conversions_treatment > n_treatment:
        raise ValueError("conversions_treatment out of bounds.")

    srm = check_srm(n_control, n_treatment, expected_treatment_ratio=expected_treatment_ratio)

    p_ctrl = conversions_control / n_control
    p_treat = conversions_treatment / n_treatment
    abs_lift = p_treat - p_ctrl
    rel_lift = (abs_lift / p_ctrl) if p_ctrl > 0 else 0.0

    # Two-proportion pooled z-test
    p_pool = (conversions_control + conversions_treatment) / (n_control + n_treatment)
    se_pool = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / n_control + 1.0 / n_treatment)))
    z_stat = abs_lift / se_pool
    p_value_z = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    # Unpooled standard error for 95% confidence interval of difference
    se_unpooled = math.sqrt(
        max(
            1e-12,
            (p_ctrl * (1.0 - p_ctrl)) / n_control + (p_treat * (1.0 - p_treat)) / n_treatment,
        )
    )
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = abs_lift - z_crit * se_unpooled
    ci_high = abs_lift + z_crit * se_unpooled

    # Achieved statistical power
    if abs(abs_lift) < 1e-9:
        achieved_power = alpha
    else:
        non_centrality = abs(abs_lift) / se_unpooled
        achieved_power = float(
            1.0 - stats.norm.cdf(z_crit - non_centrality) + stats.norm.cdf(-z_crit - non_centrality)
        )

    # Business ROI delta for treatment vs control
    gross_margin_per_conv = avg_order_value * margin_rate
    net_ctrl = conversions_control * gross_margin_per_conv
    net_treat = conversions_treatment * gross_margin_per_conv - n_treatment * promo_cost
    # Per-1000 user normalized profit delta
    profit_per_1k_ctrl = (net_ctrl / n_control) * 1000.0
    profit_per_1k_treat = (net_treat / n_treatment) * 1000.0
    net_profit_delta_per_1k = profit_per_1k_treat - profit_per_1k_ctrl

    statistically_significant = p_value_z < alpha
    if srm["srm_detected"]:
        verdict = "INVALID_SRM"
        recommendation = (
            "Eksperimen TIDAK VALID karena terdeteksi Sample Ratio Mismatch (SRM). "
            "Periksa logika randomisasi/splitting sebelum mengambil keputusan."
        )
    elif statistically_significant and abs_lift > 0 and net_profit_delta_per_1k > 0:
        verdict = "SHIP"
        recommendation = (
            "SHIP: Treatment terbukti meningkatkan konversi secara signifikan dan menghasilkan "
            "net profit positif per 1.000 pengguna."
        )
    elif statistically_significant and abs_lift > 0 and net_profit_delta_per_1k <= 0:
        verdict = "ITERATE"
        recommendation = (
            "ITERATE: Konversi naik signifikan, namun biaya promo melebihi margin. "
            "Gunakan Causal Uplift Targeting (Top Persuadables) agar ROI positif."
        )
    elif statistically_significant and abs_lift < 0:
        verdict = "STOP"
        recommendation = (
            "STOP: Treatment menurunkan konversi secara signifikan dibanding kontrol."
        )
    else:
        verdict = "ITERATE"
        recommendation = (
            "ITERATE / EXTEND: Belum signifikan secara statistik pada alpha terpilih. "
            "Perbesar ukuran sampel atau perjelas target segmen."
        )

    return {
        "srm": srm,
        "control_rate": round(p_ctrl, 5),
        "treatment_rate": round(p_treat, 5),
        "absolute_lift": round(abs_lift, 5),
        "relative_lift_pct": round(rel_lift * 100.0, 2),
        "confidence_interval_abs": [round(ci_low, 5), round(ci_high, 5)],
        "z_stat": round(float(z_stat), 4),
        "p_value": round(float(p_value_z), 6),
        "statistically_significant": statistically_significant,
        "achieved_power": round(float(achieved_power), 4),
        "net_profit_delta_per_1k": round(float(net_profit_delta_per_1k), 2),
        "verdict": verdict,
        "recommendation": recommendation,
    }
