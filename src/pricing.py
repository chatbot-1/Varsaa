"""Pricing and uncertainty calculations for rainfall index policies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.payout import calculate_payout


def price_policy_designs(rainfall_mm, designs, gamma_shape: float,
                         gamma_scale: float, insured_limit: float = 1000.0,
                         loading: float = 0.275, n_simulations: int = 100_000,
                         seed: int = 42) -> pd.DataFrame:
    """Price candidate policies by observed loss and gamma Monte Carlo.

    ``designs`` is an iterable of dictionaries with ``design``, ``trigger_mm``
    and ``exit_mm`` entries. Premiums use a simple multiplicative loading over
    pure expected payout.
    """
    values = np.asarray(rainfall_mm, dtype=float)
    if values.size == 0 or np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Historical rainfall must contain finite observations.")
    if (not np.isfinite(gamma_shape) or not np.isfinite(gamma_scale)
            or gamma_shape <= 0 or gamma_scale <= 0):
        raise ValueError("Gamma shape and scale must be finite and positive.")
    if not np.isfinite(insured_limit) or insured_limit <= 0:
        raise ValueError("Insured limit must be finite and greater than zero for pricing.")
    if not np.isfinite(loading) or loading < 0:
        raise ValueError("Loading must be finite and non-negative.")
    if (not isinstance(n_simulations, (int, np.integer))
            or not np.isfinite(n_simulations) or n_simulations < 1):
        raise ValueError("n_simulations must be positive.")

    rng = np.random.default_rng(seed)
    simulated_rainfall = stats.gamma.rvs(
        gamma_shape, loc=0, scale=gamma_scale, size=n_simulations, random_state=rng
    )
    rows = []
    for policy in designs:
        trigger = float(policy["trigger_mm"])
        exit_ = float(policy["exit_mm"])
        if not np.isfinite(trigger) or not np.isfinite(exit_) or trigger <= exit_:
            raise ValueError("Each policy needs finite rainfall levels with trigger above exit.")
        if trigger < 0 or exit_ < 0:
            raise ValueError("Policy rainfall thresholds cannot be negative.")
        historical = calculate_payout(values, trigger, exit_, insured_limit)
        simulated = calculate_payout(simulated_rainfall, trigger, exit_, insured_limit)
        historical_pure = float(np.mean(historical))
        simulated_pure = float(np.mean(simulated))
        gross_premium = simulated_pure * (1 + loading)
        rows.append({
            "design": policy["design"],
            "trigger_mm": trigger,
            "exit_mm": exit_,
            "historical_expected_payout": historical_pure,
            "historical_payout_probability": float(np.mean(historical > 0)),
            "historical_full_payout_probability": float(np.isclose(historical, insured_limit).mean()),
            "gamma_expected_payout": simulated_pure,
            "gamma_payout_probability": float(np.mean(simulated > 0)),
            "gamma_full_payout_probability": float(np.isclose(simulated, insured_limit).mean()),
            "gross_premium": float(gross_premium),
            "gamma_loss_ratio": float(simulated_pure / gross_premium) if gross_premium else np.nan,
            "premium_share_of_limit": float(gross_premium / insured_limit) if insured_limit else np.nan,
        })
    return pd.DataFrame(rows)


def bootstrap_gamma_expected_payout(rainfall_mm, trigger_mm: float, exit_mm: float,
                                    insured_limit: float = 1000.0,
                                    n_bootstrap: int = 1000,
                                    seed: int = 123) -> np.ndarray:
    """Bootstrap seasons, refit zero-origin gamma, and return pure expected payouts.

    The policy trigger and exit are held fixed at the selected design's levels;
    each resample changes the fitted rainfall distribution. The expected payout
    is integrated from the fitted gamma CDF (rather than adding Monte Carlo noise).
    """
    values = np.asarray(rainfall_mm, dtype=float)
    if (values.size < 3 or np.any(~np.isfinite(values))
            or np.any(values <= 0)):
        raise ValueError("At least three positive, finite seasons are required.")
    if (not np.isfinite(trigger_mm) or not np.isfinite(exit_mm)
            or not np.isfinite(insured_limit) or trigger_mm <= exit_mm
            or insured_limit <= 0 or not isinstance(n_bootstrap, (int, np.integer))
            or not np.isfinite(n_bootstrap) or n_bootstrap < 1):
        raise ValueError("Invalid policy levels, limit, or bootstrap count.")

    rng = np.random.default_rng(seed)
    estimates = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sample = rng.choice(values, size=values.size, replace=True)
        shape, _, scale = stats.gamma.fit(sample, floc=0)
        f_exit = stats.gamma.cdf(exit_mm, shape, loc=0, scale=scale)
        f_trigger = stats.gamma.cdf(trigger_mm, shape, loc=0, scale=scale)
        first_moment_between = shape * scale * (
            stats.gamma.cdf(trigger_mm, shape + 1, loc=0, scale=scale)
            - stats.gamma.cdf(exit_mm, shape + 1, loc=0, scale=scale)
        )
        expected_fraction = f_exit + (
            trigger_mm * (f_trigger - f_exit) - first_moment_between
        ) / (trigger_mm - exit_mm)
        estimates[i] = insured_limit * expected_fraction
    return estimates


def gamma_expected_payout(shape: float, scale: float, trigger_mm: float,
                          exit_mm: float, insured_limit: float = 1000.0) -> float:
    """Integrate the linear payout under a zero-origin gamma distribution."""
    inputs = np.asarray([shape, scale, trigger_mm, exit_mm, insured_limit], dtype=float)
    if (np.any(~np.isfinite(inputs)) or shape <= 0 or scale <= 0
            or trigger_mm <= exit_mm or exit_mm < 0 or insured_limit < 0):
        raise ValueError("Invalid gamma parameters or policy terms.")
    f_exit = stats.gamma.cdf(exit_mm, shape, loc=0, scale=scale)
    f_trigger = stats.gamma.cdf(trigger_mm, shape, loc=0, scale=scale)
    first_moment_between = shape * scale * (
        stats.gamma.cdf(trigger_mm, shape + 1, loc=0, scale=scale)
        - stats.gamma.cdf(exit_mm, shape + 1, loc=0, scale=scale)
    )
    fraction = f_exit + (
        trigger_mm * (f_trigger - f_exit) - first_moment_between
    ) / (trigger_mm - exit_mm)
    return float(insured_limit * fraction)


def normal_expected_payout(mean: float, sd: float, trigger_mm: float,
                           exit_mm: float, insured_limit: float = 1000.0) -> float:
    """Integrate the payout under a fitted normal rainfall distribution.

    Negative normal draws, though physically impossible, fall in the full-
    payout region and are capped by the policy rule. This benchmark behavior
    is exposed so model sensitivity can be compared consistently.
    """
    inputs = np.asarray([mean, sd, trigger_mm, exit_mm, insured_limit], dtype=float)
    if (np.any(~np.isfinite(inputs)) or sd <= 0 or trigger_mm <= exit_mm
            or exit_mm < 0 or insured_limit < 0):
        raise ValueError("Invalid normal parameters or policy terms.")
    f_exit = stats.norm.cdf(exit_mm, loc=mean, scale=sd)
    f_trigger = stats.norm.cdf(trigger_mm, loc=mean, scale=sd)
    z_exit = (exit_mm - mean) / sd
    z_trigger = (trigger_mm - mean) / sd
    phi_exit = stats.norm.pdf(z_exit)
    phi_trigger = stats.norm.pdf(z_trigger)
    first_moment_between = mean * (f_trigger - f_exit) + sd * (phi_exit - phi_trigger)
    fraction = f_exit + (
        trigger_mm * (f_trigger - f_exit) - first_moment_between
    ) / (trigger_mm - exit_mm)
    return float(insured_limit * fraction)
