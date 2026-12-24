"""Weighted integration, smoothing, logit scaling and prediction metrics.
"""

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss

def weighted_quantile(values, quantiles, weights):
    """Estimate quantiles using survey weights.
    Args:
        values: Observed values, shape (n,).
        quantiles: Requested quantile levels between 0 and 1.
        weights: Positive observation weights aligned with values.
    Returns:
        Quantiles interpolated at the centers of cumulative weighted mass.
    """
    values, weights = (np.asarray(values), np.asarray(weights))
    order = np.argsort(values, kind='stable')
    values, weights = (values[order], weights[order])
    return np.interp(quantiles, (np.cumsum(weights) - weights / 2) / weights.sum(), values)


def smooth_max(values, temperature):
    """Approximate a maximum with log-mean-exp and compute its gradient.
    Args:
        values: Nonempty array of values to aggregate.
        temperature: Positive smoothing temperature; smaller values approach the maximum.
    Returns:
        Pair of the smoothed value and its gradient, shaped like values.
        The gradient contains the corresponding softmax weights.
    """
    values = np.asarray(values)
    z = values / temperature
    norm = logsumexp(z)
    return (float(temperature * (norm - np.log(values.size))), np.exp(z - norm))


def quadrature_weights(points):
    """Build trapezoidal integration weights for an uneven grid.
    Args:
        points: Finite, nonempty, strictly increasing one-dimensional grid.
    Returns:
        Integration weights aligned with points. A single point receives weight 1.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 1 or not len(points) or (not np.isfinite(points).all()):
        raise ValueError('A finite one-dimensional integration grid is required.')
    if len(points) == 1:
        return np.ones(1)
    widths = np.diff(points)
    if np.any(widths <= 0):
        raise ValueError('Integration grid points must be strictly increasing.')
    return np.r_[widths[0] / 2, (widths[:-1] + widths[1:]) / 2, widths[-1] / 2]


def standardize_logits(logits, weights):
    """Compute the weighted center and standard deviation of logits.
    Args:
        logits: Predictions before the sigmoid transformation, shape (n,).
        weights: Positive observation weights.
    Returns:
        Pair of weighted mean and standard deviation. The logits are not transformed.
    """
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    mean = float(weights @ logits)
    scale = float(np.sqrt(weights @ (logits - mean)**2))
    return mean, scale


def prediction_metrics(y, scores, weights):
    """Evaluate probability predictions using survey weights.
    Args:
        y: Binary outcomes; both classes are required for AUROC.
        scores: Predicted probabilities of class 1.
        weights: Observation weights aligned with y and scores.
    Returns:
        Dictionary containing Log-loss, Brier score and AUROC.
    """
    return {
        'Log-loss': float(log_loss(y, scores, sample_weight=weights) / np.log(2.0)),
        'Brier score': float(brier_score_loss(y, scores, sample_weight=weights)),
        'AUROC': float(roc_auc_score(y, scores, sample_weight=weights)),
    }
