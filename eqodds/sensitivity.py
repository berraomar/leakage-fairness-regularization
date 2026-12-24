"""Sensitivity of held-out leakage estimates to KDE bandwidths."""

from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .density import EqualizedOddsKDE
from .evaluation import evaluate_test_choice


def _common_test_support(split_specs, held_out, ses_factors, min_ess):
    """Restrict each saved split to its test support shared by all SES bandwidths."""
    common_specs = []
    for spec in split_specs:
        mask = np.array(spec["mask"], dtype=bool, copy=True)
        # Effective sample size depends on the SES kernel alone.
        for ses_factor in ses_factors:
            kde = EqualizedOddsKDE(
                held_out["X1SES"], held_out["Y"], held_out["weight"],
                spec["ses_grid"], spec["logit_grid"],
                ses_factor * spec["ses_bandwidth"], spec["logit_bandwidth"],
            )
            mask &= kde.support(min_ess)
        if (mask.sum(axis=1) < 2).any():
            raise ValueError(f"Insufficient common SES support for {spec['name']}.")
        common_specs.append(dict(spec, mask=mask))
    return common_specs


def evaluate_bandwidth_sensitivity(cohort, penalty, strength, split_specs, params, *, factors=(0.75, 1.0, 1.25)):
    """Re-estimate held-out leakage over a grid of relative KDE bandwidths.

    Args:
        cohort: DataFrame returned by load_cohort().
        penalty: Penalty name, one of PENALTIES.
        strength: Saved penalty strength for the selected model.
        split_specs: Saved split definitions and model coefficients.
        params: Original experiment settings, including the minimum effective
            sample size used for evaluation.
        factors: Positive multipliers applied independently to the saved SES
            and score bandwidths in each split.

    Returns:
        A DataFrame with one row per bandwidth combination, split, and model.
        Leakage is measured in bits on support shared across all settings.

    Notes:
        The sweep keeps the fitted models, held-out students and evaluation
        grids fixed.
    """
    factors = tuple(factors)
    if not factors or any(not np.isfinite(factor) or factor <= 0 for factor in factors):
        raise ValueError("Bandwidth factors must be finite and positive.")
    if len(set(factors)) != len(factors):
        raise ValueError("Bandwidth factors must be distinct.")

    held_out = cohort.loc[cohort["split"].eq("test")]
    if held_out.empty:
        raise ValueError("No test observations are available.")
    common_specs = _common_test_support(
        split_specs, held_out, factors, params["validation_min_ess"],
    )

    tables = []
    with threadpool_limits(limits=1):
        for ses_factor, score_factor in product(factors, repeat=2):
            sweep_specs = [
                dict(spec, ses_bandwidth=ses_factor * spec["ses_bandwidth"],
                     logit_bandwidth=score_factor * spec["logit_bandwidth"])
                for spec in common_specs
            ]
            results = evaluate_test_choice(cohort, penalty, strength, sweep_specs, params)
            tables.append(results[["Split", "Model", "Maximal leakage (bits)"]].assign(**{
                "SES bandwidth / default": ses_factor,
                "Score bandwidth / default": score_factor,
            }))
    return pd.concat(tables, ignore_index=True)
