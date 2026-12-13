import numpy as np
import pytest

from src.payout import calculate_payout


@pytest.mark.parametrize(
    ("rainfall", "expected"),
    [(700.0, 0.0), (600.0, 0.0), (550.0, 500.0), (500.0, 1000.0), (400.0, 1000.0)],
)
def test_piecewise_payout(rainfall, expected):
    assert calculate_payout(rainfall, trigger_mm=600, exit_mm=500) == pytest.approx(expected)


def test_array_input_is_vectorized():
    result = calculate_payout(np.array([700, 550, 400]), 600, 500)
    np.testing.assert_allclose(result, [0, 500, 1000])


def test_zero_limit_always_pays_zero():
    np.testing.assert_allclose(calculate_payout([0, 550, 700], 600, 500, 0), [0, 0, 0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trigger_mm": 500, "exit_mm": 600},
        {"trigger_mm": np.nan, "exit_mm": 400},
        {"trigger_mm": 600, "exit_mm": np.inf},
        {"trigger_mm": 600, "exit_mm": 400, "insured_limit": np.nan},
        {"trigger_mm": 0, "exit_mm": -10},
        {"trigger_mm": -1, "exit_mm": -2},
    ],
)
def test_rejects_invalid_policy_terms(kwargs):
    with pytest.raises(ValueError):
        calculate_payout(500, **kwargs)


@pytest.mark.parametrize("rainfall", [[np.nan], [np.inf], [-1]])
def test_rejects_invalid_rainfall(rainfall):
    with pytest.raises(ValueError):
        calculate_payout(rainfall, 600, 400)
