"""Write tables and figures for the synthetic comparison."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ARM_NAMES = {
    'all_grades_no_previous': 'All grades · without prior score',
    'paired_no_previous': 'Paired grades 9–11 · without prior score',
    'paired_with_previous': 'Paired grades 9–11 · with prior score',
}
MODEL_NAMES = {
    'baseline': 'Dummy', 'linear': 'Linear', 'ridge': 'Ridge', 'random_forest': 'Random forest',
    'gradient_boosting': 'Gradient boosting', 'xgboost': 'XGBoost',
}
METRICS = {'mae': 'MAE (points)', 'rmse': 'RMSE (points)', 'r2': 'R²'}
COLORS = ['#657786', '#245c75', '#137c80', '#4b739f', '#a25741', '#6c528b']


def _table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    return '\n'.join(lines)


def write_report(directory, tables, manifest):
    status = manifest['xgboost']
    xgboost = (f"XGBoost {status['version']} was included."
               if status['included'] else f"XGBoost was unavailable. Import error: `{status['reason']}`.")
    sections = [
        '# Synthetic student model comparison',
        '**These results measure prediction under hypothetical simulation assumptions. '
        'They do not demonstrate real-world predictive accuracy.**',
        '## Data and split',
        f"The input was the saved `synthetic_students.csv` ({manifest['n_rows']:,} rows, "
        f"SHA-256 `{manifest['data_sha256']}`). All rows passed the synthetic provenance and existing "
        'schema checks. The source file and simulation coefficients were unchanged. '
        'The target was `next_score`, and features came from the existing allowlist. '
        'The provenance label was excluded.',
        'The master 80/20 split was stratified by grade and used seed 42. '
        'The all-grade arm excludes previous scores because grade 8 has no available prior result. '
        'The paired arms retain the same grade 9–11 students with observed previous scores on each '
        'side of the master split and differ only in whether that predictor is available. '
        'Grade 8 is evaluated in the all-grade arm. Comparisons across populations can reflect '
        'eligibility differences, so the paired arms are used to assess incremental value.',
        '## Fitting and model selection',
        'The existing scikit-learn pipeline fits median imputation with missing indicators, '
        'standard scaling, mode imputation, and one-hot encoding inside each training fold. '
        'All arms use five shuffled training folds with seed 42. The paired arms use identical folds. '
        'Grid search selects configurations by lowest mean validation MAE, then refits each model on '
        'its full training subset. The lowest validation MAE among nonbaseline models determines the '
        'displayed diagnostic model before held-out evaluation. The dummy predicts the training mean.',
        'The existing Random Forest grid uses 100 trees, maximum depths 6 or unlimited, and minimum '
        'leaf sizes 3 or 8. Gradient Boosting uses 60 or 100 trees and depths 2 or 3. Ridge tests '
        'alpha 0.1, 1, 10, and 100. XGBoost, when available, uses squared error, the histogram tree '
        'method, learning rate 0.05, 80 or 160 trees, and depths 2 or 3. Dummy and Linear use '
        f'one configuration each. {xgboost} Exact candidate scores and selected settings are in the CSVs.',
        'Metrics are MAE and RMSE in score points and R² relative to the mean of the evaluated '
        'outcomes. Cross-validation values use the arithmetic mean and population standard deviation '
        'of the five validation-fold scores for the chosen configuration. Held-out metrics use raw '
        'predictions. Negative held-out R² indicates that the model underperformed the evaluation '
        'subset mean, which can differ from the fitted Dummy prediction.',
        '## Overall evaluation',
    ]
    for arm, label in ARM_NAMES.items():
        group = tables['metrics'].loc[lambda data: data.experiment.eq(arm)]
        first = group.iloc[0]
        rows = []
        for row in group.itertuples():
            scores = [f'{getattr(row, f"cv_{metric}_mean"):.3f} ± {getattr(row, f"cv_{metric}_sd"):.3f}'
                      for metric in METRICS]
            model = MODEL_NAMES[row.model] + ('*' if row.selected_nonbaseline else '')
            rows.append([model, *scores, f'{row.mae:.3f}', f'{row.rmse:.3f}', f'{row.r2:.3f}'])
        sections.extend([
            f'### {label}',
            f'{first.n_train} train and {first.n_test} test. An asterisk marks the CV-selected nonbaseline model.',
            _table(['Model', 'CV MAE ± SD', 'CV RMSE ± SD', 'CV R² ± SD',
                    'Test MAE', 'Test RMSE', 'Test R²'], rows),
        ])

    deltas = [(MODEL_NAMES[row.model], f'{row.delta_mae:+.3f}', f'{row.delta_rmse:+.3f}', f'{row.delta_r2:+.3f}')
              for row in tables['paired_deltas'].itertuples()]
    sections.extend([
        '## Paired change from adding previous score',
        'Deltas are with previous score minus without previous score on exactly the same held-out students. '
        'Lower MAE and RMSE and higher R² indicate improved predictions.',
        _table(['Model', 'Δ MAE', 'Δ RMSE', 'Δ R²'], deltas),
        '## Held-out evaluation by grade',
    ])
    for arm, label in ARM_NAMES.items():
        group = tables['grade_metrics'].loc[lambda data: data.experiment.eq(arm)]
        grade_rows = [(row.grade, MODEL_NAMES[row.model], row.n, f'{row.mae:.3f}',
                       f'{row.rmse:.3f}', f'{row.r2:.3f}')
                      for row in group.sort_values('grade', kind='stable').itertuples()]
        sections.extend([
            f'### {label}', _table(['Grade', 'Model', 'n', 'MAE', 'RMSE', 'R²'], grade_rows),
        ])
    sections.extend([
        '## Figures and diagnostics',
        '- [Model performance](figures/model_performance.png) shows all models and held-out metrics.\n'
        '- [Actual versus predicted](figures/actual_vs_predicted.png) and '
        '[residual distributions](figures/residual_distribution.png) show the training-CV-selected '
        'nonbaseline models on held-out data. Residuals are actual minus predicted.\n'
        '- [Feature importance](figures/feature_importance.png) shows the change in validation MAE '
        'when each original feature is permuted. The selected pipeline is cloned and fit on each '
        'fold’s training rows, with five permutations on its validation rows. Error bars show sample '
        'SD across folds. Importance uses no held-out test rows.',
        '## Limitations',
        'This is one split of one synthetic cohort. The simulation shares a latent aptitude factor '
        'between previous and upcoming scores, so a benefit from prior scores is plausible by '
        'construction. Real-world distributions, missingness, and school or year effects can differ. '
        'The observed-score subset represents only eligible students. Grade-level estimates can be '
        'unstable at these sample sizes. Configuration selection and importance reuse the training '
        'folds, so CV estimates are subject to selection optimism and fold SD is not an uncertainty '
        'interval. Permutation importance is predictive and can be shared across correlated '
        'features. No inference about real students or causal effects follows from these results.',
        '## Reproduction files',
        '`manifest.json` records dataset hash, dependency versions, seeds, exact row indices for '
        'the partitions and CV folds, and the training-selected model per arm. `cv_results.csv` '
        'contains every candidate and per-fold metric. `predictions.csv` contains every held-out '
        'prediction. The other CSVs contain overall, grade, paired-delta, and importance results.',
    ])
    (directory / 'REPORT.md').write_text('\n\n'.join(sections) + '\n', encoding='utf-8')


def _save(figure, directory, filename, title):
    figure.suptitle(f'Synthetic student experiment · {title}', fontsize=15, fontweight='bold')
    figure.savefig(directory / f'{filename}.png', dpi=220)
    figure.savefig(directory / f'{filename}.pdf', metadata={'CreationDate': None})
    plt.close(figure)


def plot_comparison(directory, tables):
    figures = directory / 'figures'
    figures.mkdir()
    scores = tables['metrics']
    predictions = tables['predictions']
    importance = tables['importance']

    with plt.rc_context({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10}):
        fig, axes = plt.subplots(3, 3, figsize=(14, 11), layout='constrained')
        for row, arm in zip(axes, ARM_NAMES):
            group = scores.loc[scores.experiment.eq(arm)].set_index('model')
            models = [name for name in MODEL_NAMES if name in group.index]
            labels = [MODEL_NAMES[name] for name in models]
            for axis, (metric, label) in zip(row, METRICS.items()):
                x = np.arange(len(models))
                axis.barh(x, group.loc[models, metric], color=COLORS[:len(models)])
                axis.set_yticks(x, labels)
                axis.invert_yaxis()
                axis.axvline(0, color='#555555', linewidth=0.7)
                axis.set(title=ARM_NAMES[arm], xlabel=label, axisbelow=True)
                axis.grid(axis='x', alpha=0.25)
        _save(fig, figures, 'model_performance', 'Held-out model performance')

        scatter, scatter_axes = plt.subplots(1, 3, figsize=(13, 4.5), layout='constrained')
        residuals, residual_axes = plt.subplots(1, 3, figsize=(13, 4.5), layout='constrained', sharey=True)
        effects, effect_axes = plt.subplots(1, 3, figsize=(14, 5.2), layout='constrained')
        selected = scores.loc[scores.selected_nonbaseline, ['experiment', 'model']]
        selected_predictions = predictions.merge(selected, on=['experiment', 'model'])
        limits = selected_predictions[['actual', 'predicted']].to_numpy()
        lo, hi = min(0, limits.min()), max(300, limits.max())
        bins = np.linspace(selected_predictions.residual.min(), selected_predictions.residual.max(), 21)
        for scatter_axis, residual_axis, effect_axis, (arm, model) in zip(
            scatter_axes, residual_axes, effect_axes, selected.itertuples(index=False, name=None),
        ):
            group = selected_predictions.loc[selected_predictions.experiment.eq(arm)]
            label = f'{ARM_NAMES[arm]}\n{MODEL_NAMES[model]}'
            scatter_axis.scatter(group.actual, group.predicted, color=COLORS[1], s=16, alpha=0.55)
            scatter_axis.plot([lo, hi], [lo, hi], color='#555555', ls='--', lw=1)
            scatter_axis.set(title=label, xlim=(lo, hi), ylim=(lo, hi),
                             xlabel='Actual score', ylabel='Predicted score')
            scatter_axis.set_aspect('equal', adjustable='box')
            residual_axis.hist(group.residual, bins=bins, color=COLORS[2], edgecolor='white')
            residual_axis.axvline(0, color='#333333', ls='--', lw=1)
            residual_axis.set(title=label, xlabel='Actual minus predicted (points)', ylabel='Students')
            grouped = (importance.loc[importance.experiment.eq(arm)]
                       .groupby('feature').mae_increase.agg(['mean', 'std']).sort_values('mean'))
            effect_axis.barh(grouped.index.str.replace('_', ' '), grouped['mean'],
                             xerr=grouped['std'], color=COLORS[3], capsize=2)
            effect_axis.axvline(0, color='#333333', lw=0.8)
            effect_axis.set(title=label, xlabel='Validation MAE increase (points) ± fold SD')
        _save(scatter, figures, 'actual_vs_predicted', 'Actual versus predicted scores')
        _save(residuals, figures, 'residual_distribution', 'Held-out residual distribution')
        _save(effects, figures, 'feature_importance', 'Training-CV permutation importance')
