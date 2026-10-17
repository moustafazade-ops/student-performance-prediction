# Measured synthetic demonstration results

**No real student records or real-world findings.** Generated using 1,200 artificial rows, seed 42.

| Experiment | CV-selected model | Train / test n | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|
| no_previous | random_forest | 960 / 240 | 39.794 | 43.554 | 52.606 | 0.107 |
| previous_only | linear | 688 / 174 | 26.552 | 30.845 | 39.286 | 0.476 |
| all_features | gradient_boosting | 688 / 174 | 24.223 | 28.436 | 34.428 | 0.598 |

The previous-only and all-feature arms share exactly 688 training and 174 test rows. Their selected-model MAE difference is 2.410 points in favor of all features in this artificial sample. The all-grade no-previous arm has a different population (960 training / 240 test) and cannot establish incremental value relative to those arms.

The all-feature linear model has lower held-out MAE (27.044) than the CV-selected gradient boosting model (28.436). Selection remains based on CV, with no test-driven replacement. Forest models have substantial training–validation gaps; examine the saved learning curves. The selected no-previous forest has training MAE 30.778, CV MAE 39.794 and test MAE 43.554, consistent with overfitting and sampling variation in this simulation.

These figures do not establish educational effectiveness. The simulator embeds the predictive relationships and confounding. CV fold SD is not a confidence interval; one holdout provides limited precision. Grade groups with fewer than 20 test observations are omitted. Feature importance and residual analysis are descriptive associations.
