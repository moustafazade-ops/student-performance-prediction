# Student Academic Performance Prediction

**A reproducible machine-learning experiment on predicting examination scores (0–300) from academic history and study-related features.**

> **Research status: synthetic-data proof of concept.** All reported results concern artificially generated students, not real students. Real-world predictive accuracy has not yet been established.

## Project at a glance

- **Research question:** Does a previous exam score improve prediction when added to study habits and other available features?
- **Approach:** Generate reproducible synthetic cohorts, compare regression models against a baseline, and evaluate on a held-out test set that is not used for model selection.
- **Tools:** Python, pandas, NumPy, scikit-learn, XGBoost, Jupyter and pytest.
- **Research safeguards:** Training-only preprocessing and cross-validation, fixed random seeds, matched experimental populations, documented limitations, and an optional local-only pipeline for future consented real-data evaluation.
- **Reproducibility:** The final audit reports 29 passing tests; the approved comparison's 16 output files reproduced byte for byte in the pinned reference environment.

## Key results — synthetic experiment

The latest audited comparison uses a separately generated cohort of 1,000 hypothetical students. On the same eligible held-out subset (146 grade 9–11 students), the Ridge models selected through training cross-validation achieved:

| Feature set | Held-out MAE (score points, lower is better) |
| --- | ---: |
| Study-related features without prior exam score | 33.125 |
| Same features plus prior exam score | 28.826 |

Adding the previous score reduced MAE by **4.299 points (~13%) within this simulation**. This result reflects the simulator's assumptions; it does not demonstrate real-world accuracy, causal effects or educational effectiveness.

Read the [final comparison audit](docs/SYNTHETIC_COMPARISON_AUDIT.md) for the full experimental design, reproducibility checks and limitations.

### Earlier 1,200-student demonstration

![Regression model comparison on the earlier synthetic cohort](reports/synthetic/model_comparison.png)

The chart above belongs to the separate original 1,200-row demonstration, not to the latest 1,000-row comparison. See its [measured results](reports/SYNTHETIC_RESULTS.md) and [research notebook](notebooks/research.ipynb).

**Explore the project:** [Notebook](notebooks/research.ipynb) · [Source code](src/student_performance/) · [Test suite](tests/) · [Synthetic data assumptions](docs/SYNTHETIC_DATA.md) · [Private evaluation protocol](docs/REAL_DATA.md)

## Setup and verified workflow

Python 3.11+ (the pinned reference environment requires Python 3.12; use the standard alternative below for other supported versions). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m student_performance.research
python -m pytest -q
python scripts/execute_notebook.py
```

A standard alternative to the pinned reference environment is `python -m pip install -e '.[dev]'`. No network is used by the pipeline. Default simulation: 1,200 independent artificial students, seed 42, 20% held-out test split stratified by grade. Outputs go to ignored `artifacts/synthetic/`. The executed notebook is `notebooks/research.ipynb`; it reruns the full analysis. Smaller smoke runs can use `python -m student_performance.research --rows 160 --output artifacts/smoke`.

## Standalone synthetic dataset

After setup, run `python -m student_performance.synthetic` from the repository root. It creates `artifacts/synthetic/synthetic_students.csv` and `artifacts/synthetic/synthetic_students_summary.md` for 1,000 hypothetical students using seed 42. Each CSV row has `data_source=synthetic`. The summary reports descriptive statistics, missingness, distributions, correlations and examples of score overlap across study-time groups. The command requires both destination filenames to be free and does not read real survey responses.

See the [simulation assumptions and reproduction commands](docs/SYNTHETIC_DATA.md) for the equations, limitations and how to select model columns from the export. Synthetic performance does not establish accuracy on real students.

## Comparative synthetic experiment

After generating the standalone CSV, run `python -m student_performance.comparison`. The command reads the saved cohort and writes a report, figures, metrics, and split manifest to `artifacts/synthetic_experiment/` in a new directory. It uses a grade-stratified 80/20 split and five training folds, with separate matched comparisons for the previous-score feature. On the pinned Linux environment, use the following commands to include CPU XGBoost without changing the base dependencies:

```bash
python -m pip install --no-deps --target work/comparison-deps xgboost-cpu==3.2.0
PYTHONPATH=work/comparison-deps python -m student_performance.comparison
```

The second command replaces the plain comparison command when including XGBoost. For repeated runs, choose a fresh directory with `--output artifacts/synthetic_experiment_repeat`. The generated `REPORT.md` documents the grids, selection rule, grade results, diagnostic figures, and limitations.

The [final comparison audit](docs/SYNTHETIC_COMPARISON_AUDIT.md) records the independent checks. The [private real-data procedure](docs/REAL_DATA.md) defines the inputs and commands for evaluating the frozen Ridge model locally.

## Methodology

One master train/test split is created before imputation, encoding, scaling, EDA or fitting. EDA uses only training rows. Numeric predictors use training medians, missing indicators and scaling; categorical predictors use training modes and one-hot encoding. Grade 8's structurally unavailable previous score is never filled into an all-grade model: that model omits previous_score entirely. `ColumnTransformer` and `Pipeline` are fitted independently within each CV fold.

Each experiment compares a mean-prediction DummyRegressor, LinearRegression, RandomForestRegressor and GradientBoostingRegressor. Three shuffled training folds use MAE for selection. Forest tuning has four depth/leaf combinations; boosting tuning has four tree-count/depth combinations. Linear and baseline models have one configuration. Search results are saved. The lowest CV MAE selects the nonbaseline candidate; baseline remains a reference and can outperform the selected model. The test set is evaluated after selection; no test-driven revisions or winner selection are permitted.

1. **No previous score:** all grades 8–11, using every feature except previous_score. All four models use the same rows.
2. **Previous score only:** grades 9–11 with observed previous_score.
3. **All features:** exactly the same eligible training and test rows as experiment 2. This is the valid incremental-value comparison. Selection is performed separately in each arm.

Do not compare the no-previous experiment numerically with the other arms as evidence of incremental benefit: populations differ. Eligible students may differ systematically from those with missing previous results.

Report MAE and RMSE in score points and R² (which may be negative). Grade-specific metrics are reported only for groups with at least 20 test observations; smaller groups are omitted. Raw regression predictions are evaluated without clipping, and may exceed the target range. Do not interpret predictions as guaranteed scores.

Overfitting diagnostics include training versus validation MAE, learning curves and final test errors. CV variation is fold SD, not a confidence interval. Learning curves and permutation importance reuse training CV after model selection, so these are exploratory diagnostics with selection optimism. Permutation importance measures predictive dependence, not causal effects; correlated predictors can share or mask importance. Test residuals and error-by-grade tables are descriptive and must not drive further tuning of the same test set.

## Outputs and actual results

See [the measured synthetic results](reports/SYNTHETIC_RESULTS.md), [metrics](reports/synthetic/metrics.csv), and [grade metrics](reports/synthetic/grade_metrics.csv). All values come from executed code. Figure exports include vector PDF and 300-dpi PNG: training distributions/missingness, correlations, model comparisons, residuals, learning curves, and CV permutation importance. The full generated run includes per-candidate CV tables, prediction errors, model bundles and a provenance manifest with seeds, software versions, data hash and split row indices. Reference aggregates and figures are in `reports/synthetic/`; synthetic rows and model objects are regenerated locally.

## Saving, loading and prediction

```python
import joblib
from student_performance.data import generate, FEATURES
from student_performance.models import predict
bundle = joblib.load('artifacts/synthetic/no_previous.joblib')
example = generate(80)[FEATURES].iloc[:2]  # explicitly artificial examples
scores = predict(bundle, example)
```

Only load trusted joblib files: loading executes Python serialization code. Use matching dependency versions. Models have not been validated for decisions about real students. No web interface is included; the research workflow is the priority.

## Limitations and next research phase

The simulation assumes a latent aptitude factor, correlated study behaviors, arbitrary score equations, independent rows and approximately random survey missingness. Grade 8 previous scores are structurally missing; other fields have simulated 4% missingness. These assumptions favor some predictors and models by construction. Simulated associations, rankings and errors do not establish real-world accuracy, educational benefit, fairness or causal effects. Scores are clipped during generation, producing ceiling/floor effects. Real schools may have clustered observations, nonrandom participation, language differences, measurement error, curriculum shifts and incompatible examinations.

Before real collection, preregister the split, feature availability cutoff, eligibility rules, primary metric, sample-size rationale and experiments. Develop bilingual survey questions and obtain school permissions and appropriate consent. Future validation should include uncertainty estimates, prospective school/year holdouts and approved subgroup analyses. The current random split does not establish transfer across schools or future years.

Follow [the private evaluation procedure and schema](docs/REAL_DATA.md). The real-data evaluator can link records using anonymous tokens, drops tokens before prediction, and uses an explicit feature allowlist. Keep individual errors and all real records private.

## Repository map

- `src/student_performance/`: simulation, validation, preprocessing, models, experiments and plotting
- `notebooks/research.ipynb`: complete reproducible workflow and interpretation
- `tests/`: schema, leakage prevention, paired populations, CV selection and model round-trip checks
- `scripts/execute_notebook.py`: execute and validate notebook with a fresh kernel
- `reports/`: measured synthetic aggregates and publication-quality figures
- `docs/REAL_DATA.md`: local collection, linkage, privacy and integration procedure

Code is MIT licensed. Research users should cite the repository version/commit and explicitly identify any synthetic analysis.

## Repository audit

See the [original research audit](docs/AUDIT_REPORT.md) for the 1,200-row workflow and the [final comparison audit](docs/SYNTHETIC_COMPARISON_AUDIT.md) for the approved 1,000-row experiment and the frozen evaluation handoff. Original audit metrics and checks are preserved in `reports/audit/`.
