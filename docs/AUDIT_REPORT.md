# Repository audit — 2026-10-17

**SYNTHETIC DATA ONLY. No real-world findings or student records.**

Audited local source based on commit `fae1e86`, including the fixes described below. Nothing was pushed during this audit.

## Executed checks

Created a new virtual environment at `/workspace/work/audit-venv` without system site packages. Installed the entire pinned dependency set, then installed the project using `pip install --no-deps -e .`. `pip check` reported no broken requirements. Verified that the installed package imports using isolated Python (`python -I`) outside reliance on a source-path environment variable. This verifies a fresh Python environment on the current Linux host, not a new OS, other Python versions, or every supported platform.

Executed the full 1,200-row synthetic generator and all 12 model/experiment combinations, with three training CV folds, full small-grid tuning, learning curves, CV permutation importance, held-out evaluation, model export and six PDF/PNG figure pairs. Separately executed and validated every notebook cell using the fresh environment. Metric tables exactly match across the audit CLI, notebook, and original reference report.

## Tests and fixes

| Run | Passed | Failed | Interpretation |
|---|---:|---:|---|
| Initial targeted regression run | 8 | 2 | Empty grade-table CSV and duplicate-column diagnostic tests exposed issues |
| Interim expanded run | 17 | 1 | Started before dependency installation finished; Matplotlib import unavailable at test start |
| Final completed-environment run | 18 | 0 | All regression, scientific-invariant and end-to-end tests passed |

Final runtime: 30.09 seconds. The interim import failure was an audit execution sequencing mistake, not evidence of a model failure. The completed-environment rerun resolved it.

Fixes:

- Empty `grade_metrics.csv` now retains the six documented column headers when no grade has 20 test observations. Previously it was unreadable with `pandas.read_csv` for small runs.
- Schema validation explicitly rejects duplicate column names with the schema error. Previously duplicated numeric fields were rejected indirectly with a misleading numeric-type error.
- Invalid CV fold counts (0, 1, fractional values and booleans) receive an explicit early `ValueError`.
- Added tests and `scripts/verify_artifacts.py` for independent checks of generated outputs. These fixes do not change the reference experiment's metrics.

The expanded suite verifies deterministic generation, six invalid-data cases, duplicate columns, training-only imputation, end-to-end training and saved-model predictions, paired population equality, CV-based selection, empty grade-table readability, fold-specific medians and category vocabularies, grade 8 prediction and structural exclusion, all-missing predictor handling, invalid fold counts, and test-outcome perturbation invariance. The perturbation regression test uses linear and baseline candidates to keep it efficient; the production fitting loop is shared by all four candidates.

## Leakage and split audit

No leakage was identified in the implemented independent-row synthetic workflow. One master split precedes fitted transformations and EDA. All-grade training/test sizes are 960/240, with 60 held-out rows per grade. Eligible grade 9–11 arms both use the same 688/174 rows. Missing previous scores exclude students from both paired arms. Row-index checks establish disjointness and exact population eligibility; no target column or identifier enters the feature allowlist.

Imputation, scaling and one-hot encoding are inside `Pipeline`/`ColumnTransformer`, which GridSearchCV clones and fits within training folds. Fold-specific statistics/category vocabularies were checked explicitly. Hyperparameters and nonbaseline winners use training CV MAE; the test set does not enter selection. Changing only test outcomes left training scores, CV scores, selections and fitted-model predictions unchanged in the regression test.

Grade 8 previous scores are missing in all generated rows. The all-grade model excludes this field completely; its saved feature names were checked and grade 8 predictions succeeded. Previous-score models reject grade 8 inference. The inference schema still requires a blank previous_score field, as documented.

Independent artifact verification regenerated the synthetic frame, checked all four candidate tables in every experiment, recomputed baseline metrics from training-target means, and reloaded each selected model to reproduce its held-out metrics. See `reports/audit/artifact_checks.json`.

## Actual held-out metrics

All four models successfully trained in each experiment. A star marks the model selected using training CV MAE, not the lowest test MAE. Scores are unrounded in `reports/audit/metrics.csv`.

| Experiment | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| no_previous | baseline | 46.046 | 55.722 | -0.002 |
| no_previous | linear | 43.524 | 52.659 | 0.106 |
| no_previous | random_forest * | 43.554 | 52.606 | 0.107 |
| no_previous | gradient_boosting | 43.463 | 52.512 | 0.110 |
| previous_only | baseline | 45.122 | 54.390 | -0.004 |
| previous_only | linear * | 30.845 | 39.286 | 0.476 |
| previous_only | random_forest | 32.834 | 41.567 | 0.413 |
| previous_only | gradient_boosting | 32.052 | 40.708 | 0.437 |
| all_features | baseline | 45.122 | 54.390 | -0.004 |
| all_features | linear | 27.044 | 32.546 | 0.640 |
| all_features | random_forest | 28.807 | 35.625 | 0.569 |
| all_features | gradient_boosting * | 28.436 | 34.428 | 0.598 |

The paired CV-selected models improve from MAE 30.845 (previous only) to 28.436 (all features), a descriptive 2.410-point difference in this synthetic sample. The all-feature linear model has lower test MAE than the selected boosting model; the CV winner is preserved. Comparing the no-previous arm directly against the other arms cannot isolate feature benefit because the populations differ.

## All-grade model: grade-specific held-out results

| Grade | Test n | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| 8 | 60 | 42.644 | 51.203 | 0.145 |
| 9 | 60 | 41.026 | 50.395 | 0.132 |
| 10 | 60 | 45.121 | 54.329 | 0.083 |
| 11 | 60 | 45.427 | 54.374 | 0.060 |

## Generalization and limitations

The selected all-grade forest's training/CV/test MAE is 30.778/39.794/43.554. The selected all-feature boosting model's values are 20.012/24.223/28.436. These gaps suggest overfitting and sampling variation in this artificial sample. Learning curves and train-versus-validation scores were regenerated; no hyperparameters were changed using test results.

- Synthetic relationships and model rankings reflect invented equations, latent confounding, approximately random survey missingness and score clipping. They cannot establish real predictive accuracy, fairness, educational benefit or causal effects.
- Training CV is reused after model selection for learning curves and permutation importance; those are exploratory diagnostics with selection optimism, not unbiased external validation. Fold SD is not a confidence interval. No formal uncertainty interval or hypothesis test was implemented.
- This is one seeded random holdout on independent artificial rows. Repeated students, clustered schools and forward prediction across years require grouped or time-based splits and matching CV before real use. The schema cannot detect repeated real students after identifiers are removed.
- Grade reporting uses a minimum of 20 held-out rows, an operational threshold rather than a precision or privacy guarantee.
- Predictions are raw regression outputs and may fall outside 0–300. Models are not ready for educational decisions.
- Fresh Python 3.12/Linux reproduction was verified; other versions, clean OS images, GitHub Actions execution and real-data integration with actual student records were not executed.
- Real-data privacy relies on the documented governance, de-identification and local-access procedure; `.gitignore` and path checks are not encryption or access controls.

## Exact reproduction commands

Run from `/workspace/student-performance-prediction` (or the repository root in another checkout). These are the commands used for the completed-environment verification, with caches set to writable locations in this managed host:

```bash
python -m venv /workspace/work/audit-venv
/workspace/work/audit-venv/bin/python -m pip install -r requirements-lock.txt
/workspace/work/audit-venv/bin/python -m pip install --no-deps -e .
/workspace/work/audit-venv/bin/python -m pip check

export MPLCONFIGDIR=/workspace/work/mpl
export XDG_CACHE_HOME=/workspace/work/cache
export JUPYTER_DATA_DIR=/workspace/work/jupyter
export JUPYTER_RUNTIME_DIR=/workspace/work/runtime
export IPYTHONDIR=/workspace/work/ipython

/workspace/work/audit-venv/bin/python -m pytest -q
/workspace/work/audit-venv/bin/python -m student_performance.research --rows 1200 --output artifacts/audit_synthetic
/workspace/work/audit-venv/bin/python scripts/execute_notebook.py
/workspace/work/audit-venv/bin/python scripts/verify_artifacts.py artifacts/audit_synthetic
```

On another machine use any writable virtual-environment/cache paths in place of `/workspace/work`. Python 3.12 is required for this exact reference lock. Installation needs package-index access; training and verification use no external data or network. This managed host also required local socket permission for the notebook kernel.

## Reference versions

- Python: 3.12.14
- numpy: 2.3.5
- pandas: 2.2.3
- scipy: 1.17.0
- scikit-learn: 1.8.0
- matplotlib: 3.10.8
- joblib: 1.5.3
- pytest: 9.1.1
- nbclient: 0.11.0
- nbformat: 5.11.1

## Finalization review

Reviewed the 56 tracked or pending project files, including the executed notebook and synthetic reports, before committing the audit fixes. No real student records, personal information in project contents, credential-pattern matches or private datasets were found. Included CSV/JSON artifacts are synthetic summaries, CV tables and a synthetic split manifest; raw data and model bundles remain ignored. Historical Git author metadata retains the original configured author identity; the audit-fix commit uses a GitHub no-reply address without rewriting history.

Repository visibility was verified as private. The README accurately describes all three experiments, the matched eligible population, grade 8 structural missingness, training-only selection and synthetic-data limitations. No models or research-methodology changes were added during finalization. GitHub Actions verification for the final pushed commit is reported separately from this earlier local audit.
