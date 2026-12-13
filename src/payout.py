"""Payout rules for the rainfall index insurance simulator."""

from __future__ import annotations

import numpy as np


def calculate_payout(rainfall_mm, trigger_mm: float, exit_mm: float,
                     insured_limit: float = 1000.0):
    """Calculate a capped linear drought payout.

    The payout is zero at or above ``trigger_mm``, increases linearly as
    rainfall falls between the trigger and ``exit_mm``, and equals the full
    insured limit at or below the exit. Scalars return a float; array-like
    inputs return a NumPy array.
    """
    if not np.isfinite(trigger_mm) or not np.isfinite(exit_mm):
        raise ValueError("Trigger and exit must be finite rainfall amounts.")
    if trigger_mm <= exit_mm:
        raise ValueError("Trigger rainfall must be greater than exit rainfall.")
    if trigger_mm < 0 or exit_mm < 0:
        raise ValueError("Rainfall thresholds cannot be negative.")
    if not np.isfinite(insured_limit) or insured_limit < 0:
        raise ValueError("Insured limit must be a finite, non-negative amount.")

    rainfall = np.asarray(rainfall_mm, dtype=float)
    if np.any(~np.isfinite(rainfall)):
        raise ValueError("Rainfall values must be finite; missing values are not payouts.")
    if np.any(rainfall < 0):
        raise ValueError("Rainfall amounts cannot be negative.")

    payout = insured_limit * (trigger_mm - rainfall) / (trigger_mm - exit_mm)
    payout = np.clip(payout, 0.0, insured_limit)
    if payout.ndim == 0:
        return float(payout)
    return payout
