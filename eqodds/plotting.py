"""Validation trajectories, loss trade-offs and conditional KDE overlap figures.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

from .experiment import prepare_split
from .numerics import standardize_logits


# Color, marker and line style of each training penalty.
STYLES = {
    'Maximal leakage': ('#0067B1', 'o', '-'),
    'Binary maximal leakage': ('#B50073', 's', '--'),
    'Mean gap': ('#C05000', '^', '-'),
    'Supremum gap': ('#007142', 'X', ':'),
}


def plot_density_overlap(cohort, split_specs, params, output_path, density_split="Original", density_lambda=None,
                         density_penalty="Maximal leakage"):
    """Compare KDE overlap before and after leakage penalization.
    Args:
        cohort: DataFrame returned by load_cohort().
        split_specs: Split descriptions returned by run_experiment().
        params: Settings used to construct the splits and grids.
        output_path: PNG file to write.
        density_split: Saved split name to display.
        density_penalty: Penalty name to compare with Reference.
        density_lambda: Selected penalty lambda; None selects the largest value.
    Returns:
        None. Displays, saves and closes four panels: Reference and the
        penalized model for each outcome. SES pairs are selected from
        Reference and kept fixed when comparing the models.
    """
    spec = next((s for s in split_specs if s['name'] == density_split), None)
    if spec is None:
        raise ValueError('density_split must be one of the requested splits.')
    _, density_frames, density_designs, density_grids, _ = prepare_split(cohort, spec['seed'], params)
    density_mask = np.asarray(spec['mask'], dtype=bool)
    reference_model = next(m for m in spec['models'] if m['Regularizer'] == 'Reference')
    strength = max(m['Lambda'] for m in spec['models']) if density_lambda is None else density_lambda
    penalized_model = next((m for m in spec['models'] if m['Regularizer'] == density_penalty and m['Lambda'] == strength), None)
    if penalized_model is None:
        raise ValueError('density_lambda must be a fitted lambda value.')
    grid = density_grids['Validation']
    local_densities, local_measures = [], []
    for model in [reference_model, penalized_model]:
        theta = np.asarray(model['theta'])
        center, scale = standardize_logits(density_designs['Train'] @ theta, density_frames['Train']['weight'])
        local = grid.density(density_designs['Validation'] @ theta, center, scale)
        local_densities.append(local)
        local_measures.append(grid.measures(local, density_mask))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained', sharex=True)
    for row, title in enumerate(['Reference', f'{density_penalty} penalty, λ={strength:g}']):
        for y in [0, 1]:
            ax = axes[row, y]
            i, j = local_measures[0]['Worst pairs'][y]
            if i == j:
                i, j = np.flatnonzero(density_mask[y])[:2]
            first, second = local_densities[row]['density'][y, [i, j]]
            shared = np.minimum(first, second)
            overlap = float(np.clip(shared @ grid.q, 0., 1.))
            pairwise = float(np.log2(2 - overlap))
            ax.plot(grid.logit_grid, first, color='#087e82', lw=2, label=f'SES = {grid.ses_grid[i]:.2f}')
            ax.plot(grid.logit_grid, second, color='#d66a2c', lw=2, label=f'SES = {grid.ses_grid[j]:.2f}')
            ax.fill_between(grid.logit_grid, 0, shared, color='#8195ad', alpha=.4, label='Shared area')
            ax.set(title=f'{title} | Y = {y}', ylabel='Conditional density')
            ax.text(.03, .97, f'Overlap = {overlap:.3f}\nBinary leakage = {pairwise:.3f} bits\nAll-SES leakage = {local_measures[row]["Leakage by outcome"][y]:.3f} bits',
                    transform=ax.transAxes, va='top', fontsize=9)
            ax.legend(frameon=False, fontsize=9, loc='upper right')
            ax.grid(alpha=.15)
            ax.set_xlim(grid.logit_grid[0], grid.logit_grid[-1])
            if row == 1:
                ax.set_xlabel('Logit, standardized using training data')
    fig.suptitle(f'Validation KDE overlap: {density_split}', fontsize=13)
    fig.savefig(output_path, bbox_inches='tight', dpi=180)
    plt.show()
    plt.close(fig)


def plot_maximal_leakage_tradeoff(validation_summary, output_path):
    """Plot mean validation log-loss against maximal leakage and label each fitted strength."""
    reference = validation_summary.loc[validation_summary["Regularizer"].eq("Reference")].iloc[0]

    # Draw the validation curves in order of increasing penalty strength.
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.21, top=0.97)
    points = []
    for kind, (color, marker, _) in STYLES.items():
        curve = validation_summary.loc[validation_summary["Regularizer"].eq(kind)].sort_values("Lambda")
        ax.plot(curve["Maximal leakage (bits)"], curve["Log-loss"], marker=marker, color=color,
                markersize=6, linewidth=1.4, alpha=0.9, label=kind)
        for x, y, strength in curve[["Maximal leakage (bits)", "Log-loss", "Lambda"]].itertuples(index=False, name=None):
            points.append((x, y, strength, color))

    # Add the reference model, axis labels, and legend.
    ax.scatter(reference["Maximal leakage (bits)"], reference["Log-loss"], marker="D",
               color="#303030", zorder=4, label="Reference (λ = 0)")
    ax.set(xlabel="Conditional maximal leakage (bits)", ylabel="Weighted validation log-loss (bits)")
    ax.margins(x=0.09, y=0.19)
    ax.grid(alpha=0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3, frameon=False)

    # Place labels near their markers, keeping text clear of other labels and points.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occupied = []
    for x, y in [(x, y) for x, y, _, _ in points] + [(reference["Maximal leakage (bits)"], reference["Log-loss"])]:
        px, py = ax.transData.transform((x, y))
        occupied.append(Bbox.from_extents(px - 5, py - 5, px + 5, py + 5))

    # Find a free position for each lambda label and draw its connector.
    for x, y, strength, color in points:
        label = ax.annotate(f"{strength:g}", (x, y), xytext=(0, 0), textcoords="offset points",
                            color=color, fontsize=10, ha="center", va="center",
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                            arrowprops=dict(arrowstyle="-", color=color, lw=0.9, shrinkB=3))
        placed = False
        for distance in range(33, 126, 6):
            for dx, dy in [(0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1), (1, 0), (-1, 0)]:
                label.set_position((distance * dx, distance * dy))
                label.update_positions(renderer)
                label.update_bbox_position_size(renderer)
                box = label.get_bbox_patch().get_window_extent(renderer).padded(2)
                if ax.bbox.contains(*box.min) and ax.bbox.contains(*box.max) and not any(box.overlaps(other) for other in occupied):
                    occupied.append(box)
                    placed = True
                    break
            if placed:
                break

    # Export the figure and display it in the notebook.
    fig.savefig(output_path, dpi=180)
    plt.show()
    plt.close(fig)


def plot_validation_changes_by_strength(validation, output_path):
    """Show paired validation changes from the reference at each fitted lambda."""
    metrics = [
        ("Change in Maximal leakage (bits)", "Change in conditional maximal leakage (bits)"),
        ("Change in Log-loss", "Change in weighted log-loss (bits)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)

    # Each stored change uses the reference on the same validation split.
    for ax, (column, ylabel) in zip(axes, metrics, strict=True):
        for kind, (color, marker, style) in STYLES.items():
            rows = validation.loc[validation["Regularizer"].eq(kind)]
            summary = rows.groupby("Lambda")[column].agg(["mean", "std"])
            summary.loc[0.0] = [0.0, 0.0]
            summary = summary.sort_index()
            x = summary.index.to_numpy()
            mean = summary["mean"].to_numpy()
            sd = summary["std"].to_numpy()
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.10)
            ax.plot(x, mean, marker=marker, linestyle=style, markersize=4,
                    linewidth=1.4, alpha=0.9, color=color, label=kind)
        ax.axhline(0, linestyle=":", color="0.4", linewidth=1)
        ax.set(xlabel="Penalty strength (λ)", ylabel=ylabel)
        ax.grid(alpha=0.18)

    # A shared legend identifies the training penalty on both panels.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=4, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(output_path, dpi=180)
    plt.show()
    plt.close(fig)
