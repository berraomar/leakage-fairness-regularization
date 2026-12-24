"""Penalized logistic objective and L-BFGS optimization.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .density import PENALTIES

class EqualizedOddsObjective:

    """Weighted logistic objective with L2 and an Equalized Odds penalty.
    The last coefficient is the intercept and is excluded from L2.
    """
    def __init__(self, design, target, weights, grid, mask, l2, temperature=0.015, regularizer='Maximal leakage', gap_epsilon=0.002, score_temperature=0.002):
        """Store observations and objective settings.
        Args:
            design: Matrix (n, p), with a final column of ones for the intercept.
            target: Binary outcomes, shape (n,).
            weights: Positive survey weights, normalized to sum to one.
            grid: EqualizedOddsKDE instance matching these observations.
            mask: Common support of outcome/SES pairs.
            l2: Quadratic penalty coefficient for the first p-1 coefficients.
            temperature: Smoothing temperature for leakage maxima.
            regularizer: Penalty name selected from PENALTIES.
            gap_epsilon: Absolute-value smoothing for the gaps.
            score_temperature: Temperature of the supremum gap maximum over outcomes.
        """
        self.x = np.asarray(design, dtype=float)
        self.y = np.asarray(target, dtype=float)
        self.w = np.asarray(weights, dtype=float) / np.sum(weights)
        self.grid, self.mask, self.l2 = grid, np.asarray(mask, dtype=bool), float(l2)
        if regularizer not in PENALTIES:
            raise ValueError('Unknown equalized-odds regularizer.')
        self.regularizer, self.temperature = regularizer, temperature
        self.gap_epsilon, self.score_temperature = gap_epsilon, score_temperature

    def __call__(self, theta, strength):
        """Evaluate the penalized loss and its analytical gradient.
        Args:
            theta: Coefficients with the intercept last, shape (p,).
            strength: EO penalty strength lambda; zero skips its calculation.
        Returns:
            Pair of weighted log-loss + L2 + lambda * penalty, in bits, and gradient (p,).
        """
        z = self.x @ theta
        r = expit(z)
        value = self.w @ (np.logaddexp(0, z) - self.y * z) + 0.5 * self.l2 * (theta[:-1] @ theta[:-1])
        gradient = self.x.T @ (self.w * (r - self.y))
        gradient[:-1] += self.l2 * theta[:-1]
        if strength:
            # The loss is accumulated in nats and converted below, so scale the penalty in bits.
            strength = strength * np.log(2.0)
            penalty, dz = self.grid.penalty(z, self.mask, self.regularizer, self.temperature,
                                            self.gap_epsilon, self.score_temperature)
            value += strength * penalty
            gradient += strength * (self.x.T @ dz)
        # Express the whole objective in bits.
        return float(value / np.log(2.0)), gradient / np.log(2.0)

    def fit(self, initial, strength, maxiter=500):
        """Minimize the objective using L-BFGS-B and its analytical gradient.
        Args:
            initial: Initial coefficients, including the intercept.
            strength: EO penalty strength lambda.
            maxiter: Maximum number of optimizer iterations.
        Returns:
            scipy.optimize.OptimizeResult, including x, success and message.
            The caller must check convergence before using the coefficients.
        """
        return minimize(self, initial, args=(strength,), jac=True, method='L-BFGS-B',
                        options={'maxiter': maxiter, 'ftol': 1e-10, 'gtol': 2e-5, 'maxls': 35})
