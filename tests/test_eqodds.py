"""Checks of the fairness measures, their gradients and the saved experiment."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eqodds import experiment, paper_figures
from eqodds.density import EqualizedOddsKDE, PENALTIES
from eqodds.optimization import EqualizedOddsObjective

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/hsls_eqodds.json'
LEAKAGE, BINARY = 'Maximal leakage (bits)', 'Binary maximal leakage (bits)'


@pytest.fixture(scope='module')
def cohort():
    return experiment.load_cohort(ROOT / 'dataset/cohort.csv')


@pytest.fixture(scope='module')
def saved():
    return json.loads(RESULTS.read_text())


@pytest.fixture(scope='module')
def original_split(cohort, saved):
    return experiment.prepare_split(cohort, None, saved['parameters'])


def test_cohort_partitions(cohort):
    assert cohort['STU_ID'].is_unique
    assert cohort['split'].value_counts().to_dict() == {'train': 9453, 'validation': 3151, 'test': 3151}


@pytest.mark.parametrize('kind', PENALTIES)
def test_gradient_matches_finite_differences(kind, saved, original_split):
    _, frames, designs, grids, _ = original_split
    train, grid = frames['Train'], grids['Train']
    objective = EqualizedOddsObjective(designs['Train'], train['Y'], train['weight'], grid,
                                       grid.support(70), 0.0, regularizer=kind)
    theta = np.array(saved['splits'][0]['models'][0]['theta'])
    direction = np.random.default_rng(0).normal(size=theta.size)
    direction /= np.linalg.norm(direction)
    step = 1e-5
    numerical = (objective(theta + step * direction, 1.0)[0] - objective(theta - step * direction, 1.0)[0]) / (2 * step)
    assert objective(theta, 1.0)[1] @ direction == pytest.approx(numerical, abs=1e-6)


def test_measures_vanish_when_scores_do_not_depend_on_ses():
    # Every SES level has the same scores within each outcome.
    ses, y, logit = (a.ravel() for a in np.meshgrid(np.linspace(-1, 1, 5), [0, 1], np.linspace(-1, 1, 9),
                                                  indexing='ij'))
    grid = EqualizedOddsKDE(ses, y, np.ones(len(ses)), np.linspace(-1, 1, 5), np.linspace(-10, 10, 161), 0.3, 0.4)
    measures = grid.measures(grid.density(logit + y), np.ones((2, 5), dtype=bool))
    for name in (LEAKAGE, BINARY, 'Mean gap', 'Supremum gap'):
        assert measures[name] == pytest.approx(0, abs=1e-9)


def test_saved_measures_are_ordered(saved):
    results = pd.DataFrame(saved['results'])
    assert (results[BINARY] <= results[LEAKAGE] + 1e-9).all()
    assert (results['Mean gap'] <= results['Supremum gap'] + 1e-9).all()


def test_saved_coefficients_reproduce_saved_metrics(saved, original_split):
    _, frames, designs, grids, _ = original_split
    spec = saved['splits'][0]
    rows = experiment.evaluate_split(spec, frames, designs, grids, spec['models'], np.array(spec['mask']))
    keys = ['Regularizer', 'Lambda', 'Partition']
    expected = pd.DataFrame(saved['results']).query('Split == "Original"').set_index(keys)
    actual = rows.set_index(keys).loc[expected.index]
    for name in ('Log-loss', 'AUROC', LEAKAGE, BINARY, 'Mean gap', 'Supremum gap'):
        np.testing.assert_allclose(actual[name], expected[name], atol=1e-6)


def test_retraining_matches_saved_run(cohort, saved):
    params = {**saved['parameters'], 'lambdas': [0.5], 'extra_lambdas': {}}
    _, rows = experiment.train_split(cohort, None, params)
    keys = ['Split', 'Regularizer', 'Lambda', 'Partition']
    actual = rows.set_index(keys)
    expected = pd.DataFrame(saved['results']).set_index(keys).loc[actual.index]
    # Optimizer paths can differ slightly across platforms.
    for name in ('Log-loss', LEAKAGE):
        np.testing.assert_allclose(actual[name], expected[name], atol=5e-3)


def test_changed_settings_are_rejected(cohort, saved):
    with pytest.raises(ValueError, match='different settings'):
        experiment.run_experiment(cohort, RESULTS, 1, {**saved['parameters'], 'logit_bandwidth': 0.5})


def test_paper_figures_export(tmp_path):
    for path in paper_figures.export(RESULTS, tmp_path):
        assert path.read_text().rstrip().endswith('\\end{tikzpicture}')
