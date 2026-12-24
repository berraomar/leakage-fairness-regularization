"""Validation trade-off and held-out bandwidth sensitivity summaries."""

import numpy as np
import pandas as pd


def summarize_bandwidth_sensitivity(results, penalty):
    """Summarize held-out leakage and paired reductions across splits.

    Args:
        results: Split-level estimates from evaluate_bandwidth_sensitivity().
        penalty: Penalty name used to train the regularized model.

    Returns:
        A table indexed by SES and score bandwidth factors, with each model's
        mean leakage and the mean and smallest paired reductions in bits.
        A positive reduction indicates less leakage under regularization.
    """
    bandwidth_columns = ["SES bandwidth / default", "Score bandwidth / default"]
    paired = results.pivot(
        index=[*bandwidth_columns, "Split"], columns="Model", values="Maximal leakage (bits)",
    )
    # Pair models within each split before summarizing the reduction.
    per_split = pd.DataFrame({
        "Reference (bits)": paired["Reference"],
        "Regularized (bits)": paired[penalty],
        "Reduction (bits)": paired["Reference"] - paired[penalty],
    })
    return per_split.groupby(level=bandwidth_columns, sort=False).agg(**{
        "Reference (bits)": ("Reference (bits)", "mean"),
        "Regularized (bits)": ("Regularized (bits)", "mean"),
        "Mean reduction (bits)": ("Reduction (bits)", "mean"),
        "Smallest split reduction (bits)": ("Reduction (bits)", "min"),
    })


def validation_loss_spread(validation_summary):
    """Compare interpolated mean log-loss on the leakage interval shared by all penalties."""
    columns = ["Maximal leakage (bits)", "Log-loss"]
    reference = validation_summary.loc[validation_summary["Regularizer"].eq("Reference"), columns]
    penalized = validation_summary.loc[validation_summary["Regularizer"].ne("Reference")]
    curves = []
    for _, rows in penalized.groupby("Regularizer"):
        points = pd.concat([reference, rows.sort_values("Lambda")[columns]]).to_numpy()
        # Follow increasing penalty strength up to the first minimum leakage.
        curve = points[:points[:, 0].argmin() + 1][::-1]
        if np.any(np.diff(curve[:, 0]) <= 0):
            raise ValueError("Interpolation requires decreasing leakage up to the first minimum.")
        curves.append(curve)

    lower = max(curve[0, 0] for curve in curves)
    upper = min(curve[-1, 0] for curve in curves)
    if lower >= upper:
        raise ValueError("The validation curves have no common leakage interval.")
    leakage = np.linspace(lower, upper, 100_001)
    losses = [np.interp(leakage, curve[:, 0], curve[:, 1]) for curve in curves]
    spread = np.ptp(losses, axis=0)
    return np.trapezoid(spread, leakage) / (upper - lower), spread.max()
