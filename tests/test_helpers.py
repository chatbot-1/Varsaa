import numpy as np
import pytest

from src.helpers import below_threshold_probabilities, fit_rainfall_distributions


def test_distribution_fit_and_below_threshold_probabilities():
    values = np.array([420, 510, 570, 640, 710, 790, 850, 930, 1010, 1120], dtype=float)
    fits = fit_rainfall_distributions(values)
    assert fits["gamma"]["loc"] == 0
    assert fits["gamma"]["shape"] > 0
    result = below_threshold_probabilities(fits, [500, 700])
    assert result["gamma_probability"].between(0, 1).all()
    assert result.loc[0, "gamma_probability"] < result.loc[1, "gamma_probability"]


@pytest.mark.parametrize("values", [[1, 2], [1, np.nan, 3], [0, 1, 2], [1, np.inf, 3]])
def test_fit_rejects_too_few_nonpositive_or_nonfinite_values(values):
    with pytest.raises(ValueError):
        fit_rainfall_distributions(values)


def test_probability_helper_rejects_nonfinite_threshold():
    fits = fit_rainfall_distributions([400, 500, 600, 700])
    with pytest.raises(ValueError):
        below_threshold_probabilities(fits, [np.nan])
