"""Cohort loading, preprocessing, model training and saved result files."""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from threadpoolctl import threadpool_limits

from .density import EqualizedOddsKDE, PENALTIES
from .numerics import weighted_quantile, standardize_logits, prediction_metrics
from .optimization import EqualizedOddsObjective

CATEGORICAL = ('X1SEX', 'X1RACE')
VALIDATION_SIZE = 3151


def load_cohort(path='dataset/cohort.csv'):
    """Read the student cohort, one row per student."""
    return pd.read_csv(path, dtype={'STU_ID': str}, float_precision='round_trip')


def load_parameters(path):
    """Read the settings stored in a saved experiment."""
    return json.loads(Path(path).read_text())['parameters']


def prepare_split(cohort, seed, params):
    """Prepare partitions, preprocessing and KDE grids.
    Args:
        cohort: DataFrame returned by load_cohort().
        seed: None for the original split; otherwise a seed for stratified
            train/validation splitting. Test students are always excluded.
        params: Settings for features, grids and kernel bandwidths.
    Returns:
        Tuple (spec, frames, designs, grids, preprocess). spec describes the split; the
        other dictionaries have Train and Validation entries. Design matrices include
        the intercept. Imputation, encoding, scaling and grid definitions use
        training data only. preprocess is the fitted transformer, reusable on test data.
    """
    development = cohort.loc[cohort['split'].isin(['train', 'validation'])]
    if seed is None:
        train = development.loc[development['split'].eq('train')]
        validation = development.loc[development['split'].eq('validation')]
    else:
        train, validation = train_test_split(
            development, test_size=VALIDATION_SIZE, stratify=development['Y'], random_state=seed)
    features = params['features']
    categorical = [f for f in features if f in CATEGORICAL]
    numeric = [f for f in features if f not in CATEGORICAL]
    preprocess = ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), numeric),
        ('categorical', make_pipeline(SimpleImputer(strategy='most_frequent'),
                                     OneHotEncoder(handle_unknown='ignore', sparse_output=False)), categorical)])
    frames = {'Train': train, 'Validation': validation}
    designs = {'Train': np.c_[preprocess.fit_transform(train[features]), np.ones(len(train))],
               'Validation': np.c_[preprocess.transform(validation[features]), np.ones(len(validation))]}
    mean = np.average(train['X1SES'], weights=train['weight'])
    bandwidth = params['ses_bandwidth_scale'] * np.sqrt(np.average((train['X1SES'] - mean)**2, weights=train['weight']))
    ses_grid = weighted_quantile(train['X1SES'], np.linspace(.1, .9, params['ses_points']), train['weight'])
    logit_grid = np.linspace(*params['logit_grid'])
    grids = {name: EqualizedOddsKDE(f['X1SES'], f['Y'], f['weight'], ses_grid, logit_grid,
                                    bandwidth, params['logit_bandwidth']) for name, f in frames.items()}
    spec = {'name': 'Original' if seed is None else f'Seed {seed}', 'seed': seed,
            'ses_grid': ses_grid.tolist(), 'logit_grid': logit_grid.tolist(),
            'ses_bandwidth': float(bandwidth), 'logit_bandwidth': params['logit_bandwidth']}
    return spec, frames, designs, grids, preprocess


def evaluate_split(spec, frames, designs, grids, models, mask):
    """Compare models on the same split and common support.
    Args:
        spec: Split description, including its name.
        frames: Train and Validation data returned by prepare_split().
        designs: Preprocessed matrices, including the intercept.
        grids: KDE instances for each partition.
        models: Model records containing Regularizer, Lambda and theta.
        mask: Common support (2, SES) used for every model.
    Returns:
        DataFrame of metrics by model and partition, with changes against
        Reference in that partition. Each model's logit standardization uses
        training data. Captured KDE mass is reported as a diagnostic.
    """
    rows = []
    for model in models:
        theta = np.asarray(model['theta'])
        center, scale = standardize_logits(designs['Train'] @ theta, frames['Train']['weight'])
        for partition, frame in frames.items():
            logits, grid = designs[partition] @ theta, grids[partition]
            measures = grid.measures(grid.density(logits, center, scale), mask)
            rows.append({'Split': spec['name'], 'Regularizer': model['Regularizer'], 'Lambda': model['Lambda'],
                         'Partition': partition, **prediction_metrics(frame['Y'], expit(logits), frame['weight']),
                         **{k: v for k, v in measures.items() if not isinstance(v, list)}})
    rows = pd.DataFrame(rows)
    reference = rows.loc[rows['Regularizer'].eq('Reference')].set_index('Partition')
    for metric in ['Log-loss', 'Maximal leakage (bits)', 'Binary maximal leakage (bits)', 'Mean gap', 'Supremum gap']:
        rows['Change in ' + metric] = rows[metric] - rows['Partition'].map(reference[metric])
    return rows


def _penalty_strengths(params, kind):
    """Combine the common and penalty-specific strength grids."""
    return sorted(set(params['lambdas']) | set(params.get('extra_lambdas', {}).get(kind, ())))


def _fit_reference(design, train, ridge_c):
    """Fit the survey-weighted logistic regression without a fairness penalty."""
    model = LogisticRegression(C=np.inf if ridge_c is None else ridge_c, tol=1e-7, max_iter=3000,
                               random_state=20260910)
    with warnings.catch_warnings():
        # C=inf requests an unpenalized fit, which scikit-learn reports as ignoring C.
        warnings.filterwarnings('ignore', message='Setting penalty=None will ignore')
        model.fit(design[:, :-1], train['Y'], sample_weight=train['weight'] / train['weight'].mean())
    if model.n_iter_.max() >= model.max_iter:
        raise RuntimeError('The reference model did not converge.')
    return np.r_[model.coef_[0], model.intercept_[0]]


def train_split(cohort, seed, params):
    """Fit the reference and every penalty for one split.
    Args:
        cohort: DataFrame returned by load_cohort().
        seed: None for the original split, otherwise a splitting seed.
        params: Hyperparameters, lambda values and support thresholds.
            Set C to None to disable ridge. The optional extra_lambdas mapping
            adds strengths for individual penalties.
    Returns:
        Pair (spec, results). spec contains model coefficients and common
        support; results is a train/validation DataFrame. Every penalized fit
        starts from the same reference coefficients. Each optimization runs once;
        a failed fit reports a convergence error.
    """
    spec, frames, designs, grids, _ = prepare_split(cohort, seed, params)
    train, grid = frames['Train'], grids['Train']
    ridge_c = params['C']
    initial = _fit_reference(designs['Train'], train, ridge_c)
    training_mask = grid.support(params['train_min_ess'])
    models = [{'Regularizer': 'Reference', 'Lambda': 0., 'theta': initial.tolist()}]
    l2 = 0.0 if ridge_c is None else 1 / (ridge_c * len(train))
    for kind in PENALTIES:
        objective = EqualizedOddsObjective(
            designs['Train'], train['Y'], train['weight'], grid, training_mask, l2, regularizer=kind,
            temperature=params['leakage_temperature'], gap_epsilon=params['gap_smoothing'],
            score_temperature=params['supremum_temperature'])
        for strength in _penalty_strengths(params, kind):
            fitted = objective.fit(initial.copy(), strength)
            if not fitted.success or not np.isfinite(fitted.x).all():
                raise RuntimeError(f"{spec['name']}, {kind}, λ={strength}: {fitted.message}")
            models.append({'Regularizer': kind, 'Lambda': strength, 'theta': fitted.x.tolist()})
    mask = training_mask & grids['Validation'].support(params['validation_min_ess'])
    spec.update(models=models, mask=mask.tolist())
    return spec, evaluate_split(spec, frames, designs, grids, models, mask)


def run_experiment(cohort, path, n_splits, params):
    """Load a saved experiment and train only its missing splits.
    Args:
        cohort: DataFrame returned by load_cohort().
        path: JSON result file. A new path trains every split from scratch.
        n_splits: Number of splits, including the original split.
        params: Model settings, which must match those of an existing file.
    Returns:
        Pair (results DataFrame, requested split descriptions).
    Notes:
        Results and coefficients are saved after each completed split.
        Completed splits are never retrained or replaced. Code and environment
        changes are not detected automatically.
    """
    path = Path(path)
    run = {'parameters': params, 'splits': [], 'results': []}
    if path.exists():
        run = json.loads(path.read_text())
        if run['parameters'] != params:
            raise ValueError(f'{path.name} uses different settings. Choose a new file name.')
    seeds = [None] + [11 * i for i in range(1, n_splits)]
    names = ['Original' if seed is None else f'Seed {seed}' for seed in seeds]
    completed = {spec['name'] for spec in run['splits']}
    with threadpool_limits(limits=1):
        for seed, label in zip(seeds, names, strict=True):
            if label in completed:
                continue
            print(f'Training {label}...', flush=True)
            spec, rows = train_split(cohort, seed, params)
            run['splits'].append(spec)
            run['results'].extend(rows.to_dict(orient='records'))
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(run, separators=(',', ':'), allow_nan=False))
            temporary.replace(path)
    results = pd.DataFrame(run['results']).loc[lambda d: d['Split'].isin(names)].copy()
    specs = [spec for spec in run['splits'] if spec['name'] in names]
    print(f'{len(specs)} splits ready from {path.name}.')
    return results, specs
