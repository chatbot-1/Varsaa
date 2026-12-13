"""Reusable distribution-fitting helpers for the rainfall insurance project."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def fit_rainfall_distributions(rainfall_mm: pd.Series | np.ndarray) -> dict:
    """Fit zero-origin gamma and normal models to positive seasonal totals.

    The gamma location is fixed at zero to respect the non-negative support
    and the project brief. Returns fitted parameters and AIC values.
    """
    values = np.asarray(rainfall_mm, dtype=float)
    if values.size < 3:
        raise ValueError("At least three finite rainfall observations are required.")
    if np.any(~np.isfinite(values)):
        raise ValueError("Rainfall observations must be finite; resolve missing values before fitting.")
    if np.any(values <= 0):
        raise ValueError("Seasonal rainfall totals must be strictly positive for this fit.")

    gamma_shape, gamma_loc, gamma_scale = stats.gamma.fit(values, floc=0)
    normal_mean, normal_sd = stats.norm.fit(values)
    gamma_loglik = np.sum(stats.gamma.logpdf(
        values, gamma_shape, loc=gamma_loc, scale=gamma_scale
    ))
    normal_loglik = np.sum(stats.norm.logpdf(values, loc=normal_mean, scale=normal_sd))

    return {
        "n": int(values.size),
        "gamma": {"shape": float(gamma_shape), "loc": float(gamma_loc),
                  "scale": float(gamma_scale), "aic": float(2 * 2 - 2 * gamma_loglik)},
        "normal": {"mean": float(normal_mean), "sd": float(normal_sd),
                   "aic": float(2 * 2 - 2 * normal_loglik)},
    }


def distribution_fit_table(fits: dict) -> pd.DataFrame:
    """Format fitted parameters and AIC values for display in a notebook."""
    gamma = fits["gamma"]
    normal = fits["normal"]
    return pd.DataFrame([
        {"distribution": "Gamma (location fixed at 0)", "shape": gamma["shape"],
         "location": gamma["loc"], "scale / standard deviation": gamma["scale"],
         "mean (mm)": gamma["shape"] * gamma["scale"], "AIC": gamma["aic"]},
        {"distribution": "Normal", "shape": np.nan, "location": np.nan,
         "scale / standard deviation": normal["sd"], "mean (mm)": normal["mean"],
         "AIC": normal["aic"]},
    ])


def below_threshold_probabilities(fits: dict, thresholds_mm) -> pd.DataFrame:
    """Calculate model probabilities of seasonal rainfall below each threshold."""
    thresholds = np.asarray(thresholds_mm, dtype=float)
    if np.any(~np.isfinite(thresholds)):
        raise ValueError("Rainfall thresholds must be finite.")
    gamma = fits["gamma"]
    normal = fits["normal"]
    return pd.DataFrame({
        "threshold_mm": thresholds,
        "gamma_probability": stats.gamma.cdf(
            thresholds, gamma["shape"], loc=gamma["loc"], scale=gamma["scale"]
        ),
        "normal_probability": stats.norm.cdf(
            thresholds, loc=normal["mean"], scale=normal["sd"]
        ),
    })
