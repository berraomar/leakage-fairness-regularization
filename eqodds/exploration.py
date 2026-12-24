"""Brief cohort summaries and SES plots for the notebook."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display


PREDICTOR_NAMES = {
    'X1TXMTSCOR': 'Math achievement',
    'X1MTHEFF': 'Math self-efficacy',
    'X1MTHINT': 'Math interest',
    'X1SCHOOLBEL': 'School belonging',
    'X1SEX': 'Sex',
    'X1RACE': 'Race/ethnicity',
    'X1SES': 'SES (sensitive attribute)',
}


def _show_partition_counts(data):
    """Show the number of actual students in each cohort partition."""
    print(f'Cohort: {len(data):,} students; one row per student.')
    counts = data['split'].value_counts().reindex(['train', 'validation', 'test'])
    display(counts.rename_axis('Partition').to_frame('Students'))


def _show_predictor_summary(train):
    """List predictors and their missing-value rates before imputation."""
    print('Predictors in the original training sample')
    missing = train[list(PREDICTOR_NAMES)].isna().mean().mul(100).round(1)
    display(pd.DataFrame({'Variable': PREDICTOR_NAMES, 'Missing (%)': missing}))


def _show_outcome_balance(train):
    """Compare raw outcome counts and survey-weighted outcome proportions."""
    outcomes = train.groupby('Y').agg(
        Students=('Y', 'size'), Survey_weight=('weight', 'sum'),
    )
    shares = 100 * outcomes['Survey_weight'] / outcomes['Survey_weight'].sum()
    outcomes['Weighted share (%)'] = shares.round(1)
    outcomes.index = outcomes.index.map({0: 'No entry (Y = 0)', 1: 'Entry (Y = 1)'})
    print('Outcome balance in the original training sample')
    display(outcomes[['Students', 'Weighted share (%)']].rename_axis('Outcome'))


def _plot_ses_counts(train, bins):
    """Plot the actual number of training students in each SES interval."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    # No weights or density normalization: bar heights count observed students.
    counts, _, bars = ax.hist(
        train['X1SES'], bins=bins, color='#087e82', edgecolor='white',
    )
    ax.bar_label(bars, labels=[f'{int(n):,}' for n in counts], fontsize=7, padding=2)
    ax.set(
        xlabel='SES', ylabel='Number of students',
        title='SES distribution — training sample (unweighted counts)',
    )
    ax.set_ylim(0, max(counts) * 1.18)
    fig.tight_layout()
    plt.show()


def _plot_ses_by_outcome(train, bins):
    """Compare survey-weighted SES distributions for entry and no entry."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    outcomes = [
        (0, 'No entry (Y = 0)', '#d66a2c'),
        (1, 'Entry (Y = 1)', '#087e82'),
    ]
    for outcome, label, color in outcomes:
        group = train.loc[train['Y'].eq(outcome)]
        # Survey weights represent the population. Each curve has area 1,
        # so differences in outcome group size do not determine its height.
        ax.hist(
            group['X1SES'], bins=bins, weights=group['weight'], density=True,
            histtype='step', linewidth=2, label=label, color=color,
        )
    ax.set(
        xlabel='SES', ylabel='Survey-weighted density',
        title='SES by enrollment outcome — training sample',
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


def _show_weight_associations(train):
    """Compare weights across groups, with explicit code meanings and SES ranges."""
    # Official X1SEX and X1RACE coding: NCES base-year codebook.
    # https://nces.ed.gov/surveys/hsls09/pdf/2011328_2.pdf
    sex_labels = {1: '1 — Male', 2: '2 — Female'}
    race_labels = {
        1: '1 — American Indian/Alaska Native, non-Hispanic',
        2: '2 — Asian, non-Hispanic',
        3: '3 — Black/African-American, non-Hispanic',
        4: '4 — Hispanic, no race specified',
        5: '5 — Hispanic, race specified',
        6: '6 — More than one race, non-Hispanic',
        7: '7 — Native Hawaiian/Pacific Islander, non-Hispanic',
        8: '8 — White, non-Hispanic',
    }
    outcome_labels = {
        0: '0 — No postsecondary entry by February 2016',
        1: '1 — Postsecondary entry by February 2016',
    }

    # Quintiles contain approximately equal numbers of training students,
    # without survey weighting. Show the actual SES boundaries for each group.
    quintiles, edges = pd.qcut(train['X1SES'], 5, labels=False, retbins=True)
    ses_labels = {}
    for i in range(5):
        lower_percent, upper_percent = 20 * i, 20 * (i + 1)
        left_bracket = '[' if i == 0 else '('
        ses_labels[i] = (
            f'{i + 1} — {lower_percent}–{upper_percent}% of students; '
            f'SES {left_bracket}{edges[i]:.5f}, {edges[i + 1]:.5f}]'
        )

    groups = {
        'SES quintile (X1SES)': (quintiles, ses_labels),
        'Enrollment outcome (Y)': (train['Y'], outcome_labels),
        'Sex (X1SEX)': (train['X1SEX'], sex_labels),
        'Race/ethnicity (X1RACE)': (train['X1RACE'], race_labels),
    }
    summaries = {}
    for label, (codes, labels) in groups.items():
        # Ordered categories preserve the numeric code order in the table.
        named_groups = pd.Categorical(
            codes.map(labels), categories=list(labels.values()), ordered=True,
        )
        table = train.groupby(named_groups, observed=True)['weight'].agg(
            Students='size', Mean_weight='mean', Median_weight='median',
        )
        table.index.name = 'Group'
        summaries[label] = table.rename(columns={
            'Mean_weight': 'Mean weight', 'Median_weight': 'Median weight',
        })
    print('Weight differences across observed groups (descriptive associations)')
    display(pd.concat(summaries, names=['Characteristic']).round(2))


def explore_data(cohort):
    """Display cohort counts, training summaries, SES plots and survey weights.

    cohort is the DataFrame returned by experiment.load_cohort(). Distribution summaries use the original training partition. No models are
    fitted and no files are written.
    """
    train = cohort.loc[cohort['split'].eq('train')]
    display(cohort.head(10))

    # Tables: full-cohort partition sizes, then training predictors and outcomes.
    _show_partition_counts(cohort)
    _show_predictor_summary(train)
    _show_outcome_balance(train)

    # Use the same 30 SES intervals in both plots to ease comparison.
    bins = np.linspace(train['X1SES'].min(), train['X1SES'].max(), 31)
    _plot_ses_counts(train, bins)
    _plot_ses_by_outcome(train, bins)

    # Compare survey weights across groups using explicit category labels.
    _show_weight_associations(train)
