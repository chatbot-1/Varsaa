import numpy as np
import pytest

from src.pricing import (
    bootstrap_gamma_expected_payout,
    gamma_expected_payout,
    normal_expected_payout,
    price_policy_designs,
)


def test_gamma_analytic_expectation_agrees_with_monte_carlo():
    expected = gamma_expected_payout(8.0, 50.0, 300.0, 200.0, 1000.0)
    result = price_policy_designs(
        [200, 250, 300, 400, 500],
        [{"design": "test", "trigger_mm": 300, "exit_mm": 200}],
        gamma_shape=8.0,
        gamma_scale=50.0,
        n_simulations=250_000,
        seed=7,
    )
    assert result.loc[0, "gamma_expected_payout"] == pytest.approx(expected, abs=2.5)


def test_normal_expected_payout_is_finite_and_bounded():
    value = normal_expected_payout(800, 180, 600, 500, 1000)
    assert 0 <= value <= 1000


def test_bootstrap_is_reproducible_and_returns_requested_count():
    samples = [420, 510, 570, 640, 710, 790, 850, 930, 1010, 1120]
    first = bootstrap_gamma_expected_payout(samples, 650, 500, n_bootstrap=20, seed=9)
    second = bootstrap_gamma_expected_payout(samples, 650, 500, n_bootstrap=20, seed=9)
    assert len(first) == 20
    np.testing.assert_allclose(first, second)
    assert np.all(np.isfinite(first))


@pytest.mark.parametrize(
    "call",
    [
        lambda: gamma_expected_payout(np.nan, 1, 5, 2),
        lambda: gamma_expected_payout(1, np.inf, 5, 2),
        lambda: gamma_expected_payout(1, 1, np.nan, 2),
        lambda: normal_expected_payout(1, 1, 5, np.nan),
        lambda: normal_expected_payout(1, 0, 5, 2),
        lambda: bootstrap_gamma_expected_payout([1, 2, np.nan], 3, 1, n_bootstrap=2),
        lambda: price_policy_designs([1, 2, 3], [], np.nan, 1),
        lambda: price_policy_designs([1, 2, 3], [], 2, 1, insured_limit=0),
        lambda: price_policy_designs(
            [1, 2, 3], [{"design": "negative", "trigger_mm": 5, "exit_mm": -1}], 2, 1
        ),
        lambda: bootstrap_gamma_expected_payout([1, 2, 3], 3, 1, insured_limit=0, n_bootstrap=2),
    ],
)
def test_pricing_functions_reject_nonfinite_or_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()
