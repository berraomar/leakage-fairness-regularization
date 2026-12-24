"""Illustrate conditional KDE on reference-model training scores."""

import matplotlib.pyplot as plt
import numpy as np

from .experiment import prepare_split
from .numerics import standardize_logits


def plot_kde_construction(cohort, split_spec, params, outcome=1, ses_index=4, score=0.0):
    """Plot students, their conditional score density and a selected density value.

    split_spec provides the saved reference coefficients and the split seed.
    outcome selects Y, ses_index selects a position on the SES grid, and score
    is the standardized logit at which the density is marked. The histogram
    uses the same local student weights as the KDE.
    """
    # 1. Obtain reference logits on the training partition.
    _, frames, designs, grids, _ = prepare_split(cohort, split_spec['seed'], params)
    train, grid = frames['Train'], grids['Train']
    reference = next(m for m in split_spec['models'] if m['Regularizer'] == 'Reference')
    logits = designs['Train'] @ np.asarray(reference['theta'])
    center, scale = standardize_logits(logits, train['weight'])
    scores = np.zeros_like(logits) if scale <= 1e-12 else (logits - center) / scale
    # 2. Select the outcome and SES, then evaluate the conditional KDE.
    selected = train['Y'].to_numpy() == outcome
    alpha = grid.alpha[outcome, ses_index, selected]
    target_ses = grid.ses_grid[ses_index]
    local = grid.density(logits, center, scale)
    density = local['density'][outcome, ses_index]
    # Evaluate at the requested score with the same truncated-grid normalization.
    kernels = np.exp(-.5 * ((score - scores[selected]) / grid.h_u)**2)
    kernels /= grid.h_u * np.sqrt(2 * np.pi)
    at_score = alpha @ kernels / local['captured_mass'][outcome, ses_index]

    # 3. Plot the locally weighted scores, their smooth density and the
    # density height at the selected score. Areas correspond to probabilities.
    fig, (points_ax, density_ax) = plt.subplots(1, 2, figsize=(12, 4.2))
    # Each point is a student with the chosen outcome. Colors show their
    # local KDE weight relative to equal weighting within this outcome.
    points = points_ax.scatter(
        train.loc[selected, 'X1SES'], scores[selected], c=alpha * len(alpha),
        cmap='viridis', s=9, alpha=.65, rasterized=True,
    )
    points_ax.axvline(target_ses, color='#d66a2c', linestyle='--',
                      label=f'Target SES s = {target_ses:.2f}')
    points_ax.axhline(score, color='gray', linestyle=':')
    points_ax.set(xlabel='Student SES', ylabel='Standardized logit score',
                  title=f'Students with outcome Y = {outcome}')
    points_ax.legend(frameon=False)
    fig.colorbar(points, ax=points_ax, label='KDE weight / equal student weight')

    # A weighted histogram of the same scores provides a visual comparison
    # with the smooth mixture. Every selected student contributes to the curve.
    density_ax.hist(scores[selected], bins=35, weights=alpha, density=True,
                    color='#087e82', alpha=.18, label='Locally weighted scores')
    density_ax.plot(grid.logit_grid, density, color='#087e82', linewidth=2,
                    label='Conditional KDE')
    density_ax.vlines(score, 0, at_score, colors='#d66a2c', linestyles='--')
    density_ax.scatter([score], [at_score], color='#d66a2c', zorder=3,
                       label=f'Density at t = {score:g}: {at_score:.3f}')
    density_ax.set(xlabel='Standardized logit score t', ylabel='Density',
                   title=f'Score density at SES {target_ses:.2f}, Y = {outcome}')
    density_ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()
    plt.close(fig)
