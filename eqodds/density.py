"""Conditional KDE estimates, support, fairness measures and their derivatives.
"""

import numpy as np
from scipy.special import logsumexp

from .numerics import quadrature_weights, standardize_logits, smooth_max

PENALTIES = ('Maximal leakage', 'Binary maximal leakage', 'Mean gap', 'Supremum gap')

class EqualizedOddsKDE:

    """Estimate score distributions across SES, conditional on the outcome.
    Gaussian kernels are integrated on a common logit grid. Density axes are
    (outcome, SES, logit), with outcomes ordered as 0, 1. Survey weights enter
    the conditional densities, SES masses and outcome proportions.
    """
    def __init__(self, sensitive, target, weights, ses_grid, logit_grid, ses_bandwidth, logit_bandwidth):
        """Prepare mixture weights and support diagnostics.
        Args:
            sensitive: SES values for the n students.
            target: Binary outcomes, shape (n,), containing both classes.
            weights: Positive survey weights, shape (n,).
            ses_grid: SES positions at which to estimate conditional densities.
            logit_grid: Increasing grid of standardized logits.
            ses_bandwidth: Positive bandwidth of the SES kernel.
            logit_bandwidth: Positive bandwidth of the logit kernel.
        """
        self.ses = np.asarray(sensitive, dtype=float)
        self.y = np.asarray(target, dtype=int)
        self.w = np.asarray(weights, dtype=float)
        self.ses_grid = np.asarray(ses_grid, dtype=float)
        self.logit_grid = np.asarray(logit_grid, dtype=float)
        self.h_a, self.h_u = float(ses_bandwidth), float(logit_bandwidth)
        if self.h_a <= 0 or self.h_u <= 0 or np.any(self.w <= 0):
            raise ValueError('Bandwidths and survey weights must be positive.')
        if not (np.isfinite(self.ses).all() and np.isfinite(self.w).all() and np.isin(target, [0, 1]).all()):
            raise ValueError('Invalid SES, weights, or binary outcome.')
        if set(self.y) != {0, 1}:
            raise ValueError('Both outcomes are needed for equalized odds.')
        self.shape = (2, len(self.ses_grid), len(self.logit_grid))
        self.q = quadrature_weights(self.logit_grid)
        self.aq = quadrature_weights(self.ses_grid)
        log_kernel = -0.5 * ((self.ses_grid[:, None] - self.ses[None, :]) / self.h_a)**2
        self.alpha, self.pooled_alpha, self.ses_mass, ess = [], [], [], []
        class_mass = []
        for y in [0, 1]:
            selected = self.y == y
            log_w = log_kernel + np.where(selected, np.log(self.w), -np.inf)[None, :]
            log_total = logsumexp(log_w, axis=1)
            alpha = np.exp(log_w - log_total[:, None])
            self.alpha.append(alpha)
            pooled = self.w * selected
            class_mass.append(pooled.sum())
            self.pooled_alpha.append(pooled / pooled.sum())
            self.ses_mass.append(np.exp(log_total - logsumexp(log_total + np.log(self.aq))) * self.aq)
            ess.append(1 / np.sum(alpha**2, axis=1))
        self.alpha = np.asarray(self.alpha)
        self.pooled_alpha = np.asarray(self.pooled_alpha)
        self.ses_mass = np.asarray(self.ses_mass)
        self.ess = np.asarray(ess)
        self.class_mass = np.asarray(class_mass) / np.sum(class_mass)
        self.mixture = np.vstack([self.alpha.reshape(-1, len(self.y)), self.pooled_alpha])

    def support(self, min_ess):
        """Identify outcome/SES pairs with sufficient observations.
        Args:
            min_ess: Minimum effective sample size under the SES kernel weights.
        Returns:
            Boolean mask of shape (2, number of SES grid positions).
        """
        return self.ess >= min_ess

    def density(self, logits, center=None, scale=None, derivative=False):
        """Estimate and normalize conditional logit densities.
        Args:
            logits: Finite logits for the n observations.
            center: Standardization center; use the training center for validation.
            scale: Standardization scale. If center or scale is missing, both are
                estimated from this instance's observations.
            derivative: Include intermediate arrays needed for gradient calculations.
        Returns:
            Dictionary with density (2, SES, logits), pooled (2, logits) and
            captured masses before normalization. A near-zero scale maps all
            standardized logits to zero.
        """
        z = np.asarray(logits, dtype=float)
        if z.shape != self.y.shape or not np.isfinite(z).all():
            raise ValueError('Use finite logits of the right length.')
        if center is None or scale is None:
            center, scale = standardize_logits(z, self.w)
        u = np.zeros_like(z) if scale <= 1e-12 else (z - center) / scale
        offset = self.logit_grid[:, None] - u[None, :]
        kernel = np.exp(-0.5 * (offset / self.h_u)**2) / (np.sqrt(2 * np.pi) * self.h_u)
        raw = self.mixture @ kernel.T
        mass = raw @ self.q
        if np.any(mass <= 0):
            raise ValueError('The integration grid misses a conditional distribution. Widen logit_grid.')
        density = raw / mass[:, None]
        size = 2 * len(self.ses_grid)
        result = {'density': density[:size].reshape(self.shape), 'pooled': density[size:],
                  'captured_mass': mass[:size].reshape(self.shape[:2]),
                  'pooled_captured_mass': mass[size:]}
        if derivative:
            result.update(all_density=density, mass=mass, kernel=kernel, offset=offset, u=u, scale=scale)
        return result

    def measures(self, local, mask):
        """Compute exact grid-based EO measures on the common support.
        Args:
            local: Density and captured-mass dictionary returned by density().
            mask: Boolean support (2, SES), retaining at least two SES values per outcome.
        Returns:
            Dictionary of leakage in bits, mean and supremum gaps, measures by
            outcome, most separated SES pairs and support diagnostics. Gaps use
            total variation distance.
        """
        f, pooled = local['density'], local['pooled']
        mask = np.asarray(mask, dtype=bool)
        leakage, pairwise, gaps, pairs = [], [], [], []
        for y in [0, 1]:
            indices = np.flatnonzero(mask[y])
            selected = f[y, indices]
            leakage.append(float(np.log2(max(1., selected.max(axis=0) @ self.q))))
            tv = 0.5 * (np.abs(selected[:, None, :] - selected[None, :, :]) @ self.q)
            i, j = np.unravel_index(tv.argmax(), tv.shape)
            pairs.append([int(indices[i]), int(indices[j])])
            pairwise.append(float(np.log2(1 + tv[i, j])))
            mass = self.ses_mass[y, indices]
            mass = mass / mass.sum()
            gaps.append(float(mass @ (0.5 * np.abs(selected - pooled[y]) @ self.q)))
        captured = np.r_[local['captured_mass'][mask], local['pooled_captured_mass']]
        return {'Maximal leakage (bits)': max(leakage), 'Binary maximal leakage (bits)': max(pairwise),
                'Mean gap': float(self.class_mass @ gaps), 'Supremum gap': max(gaps),
                'Leakage by outcome': leakage, 'Binary maximal leakage by outcome': pairwise,
                'Gap by outcome': gaps, 'Worst pairs': pairs,
                'Supported SES levels': int(mask.sum()), 'Min local ESS': float(self.ess[mask].min()),
                'Min KDE grid mass': float(captured.min())}

    def penalty(self, logits, mask, kind, temperature=0.015, epsilon=0.002, outcome_temperature=0.002):
        """Compute a smoothed penalty and its gradient with respect to logits.
        Args:
            logits: Logits for the n observations.
            mask: Support (2, SES), with at least two SES values per outcome.
            kind: One of PENALTIES; validated by the objective.
            temperature: Smoothing temperature for leakage maxima.
            epsilon: Absolute-value smoothing used by the gaps.
            outcome_temperature: Temperature for the supremum gap maximum over outcomes.
        Returns:
            Pair of scalar penalty and gradient of shape (n,). The gradient includes
            logit standardization and density normalization.
        """
        local = self.density(logits, derivative=True)
        f, pooled = local['density'], local['pooled']
        mask = np.asarray(mask, dtype=bool)
        df, dp = np.zeros_like(f), np.zeros_like(pooled)
        values, gradients = [], []
        for y in [0, 1]:
            indices = np.flatnonzero(mask[y])
            selected = f[y, indices]
            if kind == 'Binary maximal leakage':
                # Compare distinct SES pairs using a smooth absolute value.
                left, right = np.triu_indices(len(indices), k=1)
                if not len(left):
                    raise ValueError('Binary maximal leakage needs two supported SES values per outcome.')
                difference = selected[left] - selected[right]
                distance = np.sqrt(difference**2 + epsilon**2)
                tv = 0.5 * (distance - epsilon) @ self.q
                pair_leakage = np.log2(1 + tv)
                value, pair_weights = smooth_max(pair_leakage, temperature)
                # Chain rule through log2(1 + TV), then each pair's two densities.
                slope = difference / distance
                pair_gradient = (pair_weights / ((1 + tv) * np.log(2)))[:, None]
                pair_gradient = pair_gradient * 0.5 * slope * self.q
                density_gradient = np.zeros_like(selected)
                np.add.at(density_gradient, left, pair_gradient)
                np.add.at(density_gradient, right, -pair_gradient)
                values.append(value)
                gradients.append(density_gradient)
            elif kind == 'Maximal leakage':
                norm = logsumexp(selected / temperature, axis=0)
                envelope = temperature * (norm - np.log(len(indices)))
                integral = float(envelope @ self.q)
                values.append(np.log2(integral))
                gradients.append(np.exp(selected / temperature - norm) * self.q / (integral * np.log(2)))
            else:
                difference = selected - pooled[y]
                distance = np.sqrt(difference**2 + epsilon**2)
                mass = self.ses_mass[y, indices]
                mass = mass / mass.sum()
                values.append(float(0.5 * mass @ (distance - epsilon) @ self.q))
                slope = np.divide(difference, distance, out=np.zeros_like(difference), where=distance > 0)
                gradients.append(0.5 * mass[:, None] * slope * self.q)
        if kind == 'Mean gap':
            value, outer = float(self.class_mass @ values), self.class_mass
        else:
            value, outer = smooth_max(values, temperature if kind in ('Maximal leakage', 'Binary maximal leakage') else outcome_temperature)
        for y in [0, 1]:
            df[y, mask[y]] = outer[y] * gradients[y]
            if kind not in ('Maximal leakage', 'Binary maximal leakage'):
                dp[y] = -df[y].sum(axis=0)
        derivative = np.vstack([df.reshape(-1, len(self.logit_grid)), dp])
        derivative = (derivative - (derivative * local['all_density']).sum(axis=1)[:, None] * self.q) / local['mass'][:, None]
        du = np.sum((self.mixture.T @ derivative) * local['kernel'].T * local['offset'].T / self.h_u**2, axis=1)
        weights = self.w / self.w.sum()
        u, scale = local['u'], local['scale']
        dz = np.zeros_like(du) if scale <= 1e-12 else (du - weights * du.sum() - weights * u * (du @ u)) / scale
        return float(value), dz
