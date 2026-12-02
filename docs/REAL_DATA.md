# Private evaluation on real student data

This procedure evaluates the frozen Ridge pipeline from the approved synthetic comparison. The model uses `previous_score` and applies to grades 9–11 with observed prior scores. The private evaluation uses the fitted synthetic preprocessing and calls prediction only.

## Prepare the frozen model before collecting evaluation data

From the repository root with the pinned Linux environment, reproduce the approved synthetic run if its artifacts are absent. The reference used CPython 3.12.14, scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3 and XGBoost 3.2.0. Run only the steps whose output files or directories are absent:

```bash
python -m student_performance.synthetic
python -m pip install --no-deps --target work/comparison-deps xgboost-cpu==3.2.0
PYTHONPATH=work/comparison-deps python -m student_performance.comparison
python -m student_performance.frozen_ridge
```

The freeze command requires matching input, manifest, and prediction checksums for the approved six-model experiment. It rebuilds the final refit with the recorded 570 training rows and fixed Ridge alpha 10, verifies the reproduced predictions on the synthetic holdout, and stores the pipeline and provenance in `artifacts/synthetic_frozen_ridge/`. Keep the bundle and metadata together. Use only a bundle generated locally from the trusted project sources. Joblib deserialization executes Python code, and the checksum provides an integrity check within a trusted workspace. The evaluator checks the model version and checksum. XGBoost is needed only to reconstruct the reference comparison, and the Ridge evaluator uses the base dependencies.

## Collect and link records privately

1. Obtain school permission and appropriate consent and assent. Agree on access, retention, withdrawal, and deletion with the school. Review applicable local privacy requirements with the responsible official.
2. Use a single row per student and a common predictor cutoff before the upcoming exam. Specify the survey recall window, exam definitions, and eligible cohort before viewing the results. Verify that previous and upcoming exam scales are comparable. The pipeline receives no timestamps and depends on the custodian to verify chronology and outcome availability.
3. Prepare the files on a school-approved local machine. Use a restricted `data/private/` directory from the repository root. Keep the identifying crosswalk and identifying fields with the custodian outside the project. Use random anonymous tokens as linkage keys. Avoid identifiers derived from names, contact information, government numbers, or school IDs.
4. Choose one of the following input schemas. The CSV must be UTF-8 and use the exact documented headers. Headers may appear in any order. Identified fields and free text are outside the schema.

| Mode | File | Columns |
| --- | --- | --- |
| Prelinked | Linked CSV | All ten features below and `next_score`. An optional `student_id` is checked for uniqueness and then dropped. Without it, the custodian must verify one row per student. |
| Anonymous-ID join | Survey CSV | `student_id` and all features below except `previous_score`. |
| Anonymous-ID join | Exam CSV | `student_id`, `previous_score`, `next_score`. The custodian prepares one row with both exam periods for each token. |

Linkage tokens are case-sensitive strings of 1–128 ASCII letters, digits, underscores or hyphens. The validator trims surrounding whitespace, preserves leading zeros, and rejects duplicates in either input before joining. Token format checks cannot verify anonymity. The one-to-one join retains survey rows and counts unmatched records on both sides. The evaluator removes the linkage key before predicting and reports only aggregate flow counts.

| Field | Accepted values |
| --- | --- |
| `grade` | Required integer 8–11 |
| `sector` | Azerbaijani or Russian |
| `study_hours_per_week` | Hours outside school, 0–60 |
| `study_days_per_week` | Integer study days, 0–7 |
| `sleep_hours` | Mean nightly hours, 0–14 |
| `attendance` | Percentage of scheduled classes attended in recall period, numeric 0–100 |
| `tutoring` | yes or no |
| `practice_frequency` | rarely (less than weekly), weekly (1–6 days per week), daily |
| `study_consistency` | low (0–2 planned sessions completed per week), medium (3–4), high (5–7) |
| `previous_score` | Most recent comparable exam before cutoff, 0–300. Blank for grade 8. |
| `next_score` | Official upcoming exam result on the 0–300 scale. |

The validator trims field values, normalizes category case, and interprets blank, NA and N/A as missing. Use decimal points for numbers and omit percentage signs. Invalid values, duplicate IDs, extra columns, malformed rows, and out-of-range values require custodian review. Optional survey-feature blanks reach the frozen imputer. Grade 8 and rows missing a previous or upcoming score are excluded in that order. Outcomes are never imputed. Verify the flow counts and investigate selective linkage or missingness. The documented survey categories are provisional and should be piloted in both languages.

## Run the external check

Use a new output directory within `data/private/`. Choose the command matching the available inputs:

```bash
python -m student_performance.real_evaluation \
  --survey data/private/survey.csv --exams data/private/exams.csv \
  --output data/private/external_evaluation

python -m student_performance.real_evaluation \
  --linked data/private/linked.csv --output data/private/external_evaluation
```

`summary.json` contains the cohort counts, model checksum, MAE and RMSE in score points, and R² for two or more outcomes with variation. With zero eligible rows, all metrics are unavailable. Predictions use the frozen Ridge output without clipping. `prediction_errors.csv` contains signed `actual − predicted` errors and absolute errors only, in eligible survey order. It remains sensitive even without identifiers or raw scores. The new output directory and files use owner-only permissions. Keep both reports private and never commit or publish individual errors or academic records. Release only authorized, disclosure-reviewed aggregates. The Git ignore rules help prevent accidental staging and do not replace host access controls.

The legacy `student_performance.research --real-csv` entry point trains models. Use `student_performance.real_evaluation` for this external check and predeclare any later model development separately.

A small, potentially selective sample gives unstable error estimates and R². Participation, linkage and observed prior-score coverage may differ across students. Exam comparability and school, classroom, or year effects can also limit transfer. An individual score residual does not justify decisions about a student. Conclusions apply to the evaluated sample.
