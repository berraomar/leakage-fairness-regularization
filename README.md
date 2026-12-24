# Leakage regularization for equalized odds on HSLS:09

Code and saved results for the application section of

> **Relationships Between Fairness and Privacy Measures**
> Salim Najib, Omar Berrada\*, Tamara Paris\*, Yanina Y. Shkel (\*equal contribution)

We predict whether U.S. high school students enroll in postsecondary education, and penalize the information that the score reveals about socioeconomic status (SES) once the outcome is known. The [notebook](hsls_eqodds.ipynb) compares four penalties added to a survey-weighted logistic regression: conditional maximal leakage, conditional binary maximal leakage, and the mean and supremum gaps adapted from Jiang et al. (2022).

![Validation log-loss against maximal leakage](figures/leakage_tradeoff.png)

## Why penalize maximal leakage?

Conditional maximal leakage measures how much the score can reveal about a student's SES beyond what the enrollment outcome already tells you. We use it as a penalty for four reasons:

- It is zero exactly when the score satisfies equalized odds.
- It bounds the worst equalized odds gap. If leakage is at most log₂(1 + ε) bits, no two SES levels can differ by more than ε in total variation, for either outcome.
- The bound carries over to decisions. Applying a threshold to the score, or any other transformation that uses only the score, cannot increase leakage.
- It is measured in bits, like the log-loss, so λ is easy to read: in the training objective, reducing leakage by one bit is worth λ bits of log-loss.

These guarantees hold for the true score distributions. The numbers below are estimates.

## Main results

- At equal leakage, the four penalties cost nearly the same. Over their common range (0.189 to 0.804 bits), the validation log-loss of the best and worst penalties differs by 0.0012 bits on average and 0.0120 bits at most. We therefore favor maximal leakage for the properties above, not for better predictions.
- Lower leakage costs predictive performance. The table averages ten training splits on the same 3,151 held-out students.

| Model | Accuracy | AUROC | Log-loss (bits) | Maximal leakage (bits) | Worst equalized odds gap |
|---|---:|---:|---:|---:|---:|
| Constant score (enrollment rate) | 70.1% | 0.500 | 0.880 | 0 | 0 |
| Reference, λ = 0 | 74.6% | 0.779 | 0.731 | 0.814 | 66.7 pp |
| Maximal leakage penalty, λ = 0.5 | 71.4% | 0.693 | 0.808 | 0.265 | 13.4 pp |

We chose λ = 0.5 to show what a strong penalty does, without tuning it. We estimate leakage and the gaps with kernel densities at nine SES levels, from the 10th to the 90th percentile, so these numbers don't tell you what happens for the 10% of students with the lowest SES or the 10% with the highest.

## Run the notebook

With Python 3.14:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab hsls_eqodds.ipynb
```

Run all cells from top to bottom. This takes under a minute because the notebook reads the fitted coefficients from [results/hsls_eqodds.json](results/hsls_eqodds.json).

To refit the models, change `RESULTS` in Section 3.3 of the notebook to a new file name. The 370 fits take about five minutes on an Apple silicon laptop. Existing result files are never overwritten.

## Where each figure comes from

| Output | Source |
|---|---|
| Paper, change in leakage and in log-loss by λ | `python -m eqodds.paper_figures` |
| Paper, log-loss against leakage | `python -m eqodds.paper_figures` |
| [density_overlap.png](figures/density_overlap.png) | Notebook, Section 5.1 |
| [changes_by_strength.png](figures/changes_by_strength.png) | Notebook, Section 5.2 |
| [leakage_tradeoff.png](figures/leakage_tradeoff.png) | Notebook, Section 5.3 |
| Held-out table and bandwidth sensitivity | Notebook, Section 6 |

The command writes PGFPlots files to `figures/paper/`, which is not included in the repository.

## Repository layout

```text
hsls_eqodds.ipynb       Full analysis, with explanations
dataset/                Student cohort and its documentation
results/                Settings, coefficients and metrics of the saved run
figures/                Notebook figures
eqodds/
  density.py            Conditional KDE, fairness measures and gradients
  optimization.py       Penalized objective and L-BFGS fit
  experiment.py         Preprocessing, splits, training and saved runs
  evaluation.py         Held-out evaluation
  sensitivity.py        Sensitivity to KDE bandwidths
  reporting.py          Summary tables
  plotting.py           Notebook figures
  paper_figures.py      Paper figures
  kde_illustration.py   KDE illustration
  exploration.py        Cohort description
  numerics.py           Weighted statistics and integration
tests/                  Gradients, measures and reproduction of the saved run
```

## Tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Citation

```bibtex
@misc{najib_fairness_privacy,
  title  = {Relationships Between Fairness and Privacy Measures},
  author = {Najib, Salim and Berrada, Omar and Paris, Tamara and Shkel, Yanina Y.}
}
```

## License

The code is under the [MIT License](LICENSE). The cohort is derived from public-use data of the National Center for Education Statistics, described in [dataset/README.md](dataset/README.md).
