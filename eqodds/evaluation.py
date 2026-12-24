"""Held-out test evaluation of a saved model.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .density import EqualizedOddsKDE, PENALTIES
from .experiment import prepare_split
from .numerics import prediction_metrics, standardize_logits

def evaluate_test_choice(cohort, penalty, strength, split_specs, params, *, threshold=0.5):
    """Evaluate a saved model on held-out test students.
    Args:
        cohort: DataFrame returned by load_cohort().
        penalty: Penalty name, one of PENALTIES.
        strength: Saved lambda value for that penalty.
        split_specs: Model coefficients and split descriptions from run_experiment().
        params: Settings used for that experiment.
        threshold: Predict enrollment when the probability is at least this value.
    Returns:
        DataFrame with Reference and selected-model rows for each split,
        test metrics, support diagnostics and changes against Reference.
        Every split uses the same test students.
    Notes:
        Rebuilds the requested splits. Preprocessing is fitted on training
        data only. Common test support is restricted to the saved region.
        Neither the cohort nor the saved experiment is modified.
    """
    if not 0 <= threshold <= 1:
        raise ValueError('The classification threshold must be between 0 and 1.')
    if penalty not in PENALTIES:
        raise ValueError(f'Choose a penalty from {PENALTIES}.')
    choices = []
    for spec in split_specs:
        reference = next(m for m in spec['models'] if m['Regularizer'] == 'Reference')
        selected = next((m for m in spec['models']
                         if m['Regularizer'] == penalty and m['Lambda'] == strength), None)
        if selected is None:
            raise ValueError(f"No saved {penalty} model at lambda={strength} for {spec['name']}.")
        choices.append((spec, [reference, selected]))
    test = cohort.loc[cohort['split'].eq('test')].copy()
    if test.empty:
        raise ValueError('No test observations are available.')
    rows = []
    for spec, models in choices:
        _, frames, designs, _, preprocess = prepare_split(cohort, spec['seed'], params)
        train = frames['Train']
        if set(test['STU_ID']) & set(pd.concat(list(frames.values()))['STU_ID']):
            raise ValueError('Test observations overlap with training or validation.')
        test_design = np.c_[preprocess.transform(test[params['features']]), np.ones(len(test))]
        mask = np.asarray(spec['mask'], dtype=bool).copy()
        grid = EqualizedOddsKDE(test['X1SES'], test['Y'], test['weight'], spec['ses_grid'], spec['logit_grid'],
                                spec['ses_bandwidth'], spec['logit_bandwidth'])
        mask &= grid.support(params['validation_min_ess'])
        evaluated = []
        for model in models:
            theta = np.asarray(model['theta'])
            center, scale = standardize_logits(designs['Train'] @ theta, train['weight'])
            logits = test_design @ theta
            local = grid.density(logits, center, scale)
            measures = grid.measures(local, mask)
            measures = {k: v for k, v in measures.items() if not isinstance(v, list)}
            evaluated.append((model, expit(logits), measures))
        for model, scores, measures in evaluated:
            correct = (scores >= threshold) == test['Y'].to_numpy()
            accuracy = np.average(correct, weights=test['weight'])
            rows.append({'Split': spec['name'], 'Model': model['Regularizer'], 'Lambda': model['Lambda'],
                         'Weighted accuracy': float(accuracy), 'Test students': len(test),
                         **prediction_metrics(test['Y'], scores, test['weight']), **measures})
    table = pd.DataFrame(rows)
    metrics = ['Log-loss', 'Maximal leakage (bits)', 'Mean gap', 'Supremum gap']
    baseline = table.loc[table['Model'].eq('Reference')].set_index('Split')
    for metric in metrics:
        table['Change in ' + metric] = table[metric] - table['Split'].map(baseline[metric])
    return table


def _constant_score_baseline(cohort, split_specs, params, threshold):
    """Score every test student with the training enrollment rate of each split."""
    test = cohort.loc[cohort['split'].eq('test')]
    rows = []
    for spec in split_specs:
        train = prepare_split(cohort, spec['seed'], params)[1]['Train']
        rate = np.average(train['Y'], weights=train['weight'])
        scores = np.full(len(test), rate)
        correct = (scores >= threshold) == test['Y'].to_numpy()
        rows.append({'Weighted accuracy': np.average(correct, weights=test['weight']),
                     **prediction_metrics(test['Y'], scores, test['weight'])})
    return pd.DataFrame(rows).mean()


def held_out_comparison(cohort, penalty, strength, split_specs, params, *, threshold=0.5):
    """Average held-out metrics for a constant score, the reference and one penalized model.

    The constant score carries no information about SES, so its leakage and gaps are zero.
    """
    with threadpool_limits(limits=1):
        test = evaluate_test_choice(cohort, penalty, strength, split_specs, params, threshold=threshold)
    constant = _constant_score_baseline(cohort, split_specs, params, threshold)

    # Convert binary leakage to a probability gap before averaging across splits.
    metrics = pd.DataFrame({
        "Model": test["Model"],
        "Accuracy (%)": 100 * test["Weighted accuracy"],
        "AUROC": test["AUROC"],
        "Log-loss (bits)": test["Log-loss"],
        "Maximal leakage (bits)": test["Maximal leakage (bits)"],
        "Worst EO gap (pp)": 100 * (2 ** test["Binary maximal leakage (bits)"] - 1),
        "Mean gap (pp)": 100 * test["Mean gap"],
        "Supremum gap (pp)": 100 * test["Supremum gap"],
    })
    summary = metrics.groupby("Model").mean().loc[["Reference", penalty]]
    summary.loc["Constant"] = {
        "Accuracy (%)": 100 * constant["Weighted accuracy"], "AUROC": constant["AUROC"],
        "Log-loss (bits)": constant["Log-loss"], "Maximal leakage (bits)": 0.0,
        "Worst EO gap (pp)": 0.0, "Mean gap (pp)": 0.0, "Supremum gap (pp)": 0.0,
    }
    summary = summary.loc[["Constant", "Reference", penalty]]
    summary.index = pd.Index(
        ["Constant score (enrollment rate)", "Reference (λ = 0)", f"{penalty} (λ = {strength:g})"],
        name="Model",
    )
    return summary
