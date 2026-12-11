import pytest

from src.ab_testing import analyze_ab_test, calculate_sample_size, check_srm


def test_srm_passes_for_balanced_split():
    res = check_srm(n_control=5010, n_treatment=4990)
    assert res["srm_detected"] is False
    assert res["status"] == "PASSED"


def test_srm_detects_biased_split():
    res = check_srm(n_control=5000, n_treatment=4200)
    assert res["srm_detected"] is True
    assert "FAILED" in res["status"]


def test_sample_size_decreases_with_larger_mde():
    small_mde = calculate_sample_size(baseline_rate=0.12, mde_relative=0.10)
    large_mde = calculate_sample_size(baseline_rate=0.12, mde_relative=0.25)
    assert small_mde["sample_size_per_variant"] > large_mde["sample_size_per_variant"]
    assert large_mde["total_sample_size"] == 2 * large_mde["sample_size_per_variant"]


def test_ab_test_verdicts():
    ship = analyze_ab_test(
        n_control=5000,
        conversions_control=600,
        n_treatment=5010,
        conversions_treatment=950,
    )
    assert ship["verdict"] == "SHIP"
    assert ship["statistically_significant"] is True

    invalid = analyze_ab_test(
        n_control=5000,
        conversions_control=600,
        n_treatment=4100,
        conversions_treatment=800,
    )
    assert invalid["verdict"] == "INVALID_SRM"

    with pytest.raises(ValueError):
        analyze_ab_test(n_control=100, conversions_control=150, n_treatment=100, conversions_treatment=10)
