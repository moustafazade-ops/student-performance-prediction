# Replacing synthetic data with real records

The supplied data and results are entirely synthetic. Do not upload real records to this repository or notebook outputs.

1. Obtain school approval and appropriate guardian consent/student assent before collection; agree purpose, access, retention and deletion with the school. Review applicable Azerbaijani privacy requirements with the responsible school official.
2. Define one row per student and one upcoming examination. Collect predictors before the examination using a fixed recall window (e.g. the preceding four school weeks). Record the cutoff and examination date separately in the protected study log. Verify that the 0–300 exam scale and content are comparable across grades, sectors and years; otherwise analyze exams separately.
3. Google Forms must not collect names or email addresses by default. If linkage to official results is required, the school custodian maintains a random linkage token and the identifying crosswalk in separate encrypted storage. Do not use public Forms response sheets. Export only with authorized access, then remove linkage tokens before modeling. Never collect account passwords.
4. Use the schema below. Export a de-identified CSV into `data/private/real.csv`. Keep names, tokens, dates of birth, emails, free text, school IDs and the crosswalk outside the modeling CSV. Restrict permissions and backups. `.gitignore` is an accident-prevention measure, not encryption or a privacy guarantee.
5. Resolve duplicated students and mismatched outcomes with the custodian. Do not deduplicate solely by identical predictor rows. Confirm one independent student per row. This repository's random split is unsuitable for repeated students, multiple schools with clustering, or longitudinal records: replace it with student/school groups or a forward-time split and grouped CV before fitting. Never tune on the final cohort.
6. Preserve grade 8 previous scores as blank, not zero. Missing grade 9–11 scores are allowed; the paired comparison excludes those students from BOTH arms. Missing outcomes are rejected: investigate and document exclusions rather than impute them. Review differential consent, missingness, and linkage failure by grade/sector.
7. Run `python -m student_performance.research --real-csv data/private/real.csv --output data/private/results`. The command requires `private` in both paths and validates exact columns. Keep all real artifacts, including models, split manifests, plots and residuals, private. They can disclose sensitive information. Do not run the public synthetic notebook on private data.
8. Review aggregate outputs manually; suppress small groups, and assess residual errors by sector, grade, score band and other approved subgroups. Grade metrics require at least 20 test rows; this is an operational reporting threshold, not evidence of precision or a privacy guarantee. Estimate uncertainty and validate prospectively before any practical use.
9. Only release approved, disclosure-reviewed aggregates. Never commit student-level records, residuals, model objects, notebook outputs or split manifests from real data. Check staged files and Git history before publishing. Follow agreed deletion and retention rules.

## CSV data dictionary

| Field | Definition / accepted values |
|---|---|
| grade | Required integer 8–11 |
| sector | Azerbaijani or Russian |
| study_hours_per_week | Hours outside school, 0–60 |
| study_days_per_week | Integer days with study, 0–7 |
| sleep_hours | Mean nightly hours, 0–14 |
| attendance | Percentage of scheduled classes attended in recall window, 0–100 |
| tutoring | yes / no (any additional tutoring in window) |
| practice_frequency | rarely (<weekly), weekly (1–6 days/week), daily |
| study_consistency | low (0–2 planned sessions completed per week), medium (3–4), high (5–7); pilot these definitions |
| previous_score | Most recent comparable official examination before cutoff, 0–300; blank for grade 8 |
| next_score | Official upcoming examination result, 0–300; required for training |

Behavior fields may be blank and are imputed inside training folds. The score-only comparison requires observed previous scores. The ordinal survey categories are one-hot encoded to avoid assuming equal intervals. These survey definitions are provisional and should be piloted in both languages; use careful translation and measure agreement between self-report and records where feasible.
