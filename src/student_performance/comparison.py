"""Compare regressors on the approved synthetic student CSV."""

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
import tempfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

from .data import FEATURES, SEED, validate
from .models import candidates, metrics, pipeline

INPUT = Path('artifacts/synthetic/synthetic_students.csv')
OUTPUT = Path('artifacts/synthetic_experiment')
TARGET = 'next_score'
FOLDS = 5
SCORING = {'mae': 'neg_mean_absolute_error', 'rmse': 'neg_root_mean_squared_error', 'r2': 'r2'}


@dataclass
class Arm:
    features: list[str]
    train: np.ndarray
    test: np.ndarray


def _read_synthetic(path):
    contents = path.read_bytes()
    frame = pd.read_csv(BytesIO(contents))
    if 'data_source' not in frame or not frame.data_source.eq('synthetic').all():
        raise ValueError('Expected data_source=synthetic on every row')
    return validate(frame.drop(columns='data_source')), hashlib.sha256(contents).hexdigest()


def _models():
    models = candidates()
    models['ridge'] = (Ridge(), {'model__alpha': [0.1, 1.0, 10.0, 100.0]})
    try:
        import xgboost
    except (ImportError, OSError) as exc:
        return models, {'included': False, 'reason': str(exc)}

    models['xgboost'] = (
        xgboost.XGBRegressor(objective='reg:squarederror', tree_method='hist',
                             learning_rate=0.05, random_state=SEED, n_jobs=1),
        {'model__n_estimators': [80, 160], 'model__max_depth': [2, 3]},
    )
    return models, {'included': True, 'version': xgboost.__version__}


def _arms(frame):
    train, test = train_test_split(
        np.arange(len(frame)), test_size=0.2, random_state=SEED, stratify=frame.grade,
    )
    eligible = (frame.grade.ge(9) & frame.previous_score.notna()).to_numpy()
    paired_train, paired_test = train[eligible[train]], test[eligible[test]]
    without_previous = [field for field in FEATURES if field != 'previous_score']
    return {
        'all_grades_no_previous': Arm(without_previous, train, test),
        'paired_no_previous': Arm(without_previous, paired_train, paired_test),
        'paired_with_previous': Arm(FEATURES, paired_train, paired_test),
    }


def _fold_metrics(search, index):
    output = {}
    for metric in SCORING:
        sign = 1 if metric == 'r2' else -1
        results = search.cv_results_
        output[f'cv_{metric}_mean'] = sign * results[f'mean_test_{metric}'][index]
        output[f'cv_{metric}_sd'] = results[f'std_test_{metric}'][index]
        for fold in range(FOLDS):
            output[f'fold_{fold + 1}_{metric}'] = sign * results[f'split{fold}_test_{metric}'][index]
    return output


def _training_importance(model, X, y, cv):
    for fold, (fit, validation) in enumerate(cv, 1):
        local = clone(model).fit(X.iloc[fit], y.iloc[fit])
        importance = permutation_importance(
            local, X.iloc[validation], y.iloc[validation], scoring=SCORING['mae'],
            n_repeats=5, random_state=SEED, n_jobs=1,
        )
        for field, value in zip(X.columns, importance.importances_mean):
            yield {'fold': fold, 'feature': field, 'mae_increase': value}


def run(input_csv=INPUT, output=OUTPUT):
    """Fit all grids using only training data and export the held-out evaluation."""
    frame, checksum = _read_synthetic(input_csv)
    if output.exists():
        raise FileExistsError(f'Choose a new experiment directory. Already exists: {output}')
    arms = _arms(frame)
    models, xgboost_status = _models()
    results, grade_results, predictions, cv_results, importances = [], [], [], [], []
    protocol, fitted = {}, {}
    for name, arm in arms.items():
        X, y = frame.loc[arm.train, arm.features], frame.loc[arm.train, TARGET]
        cv = list(KFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(X))
        searches = {}
        for model_name, (estimator, params) in models.items():
            search = GridSearchCV(
                pipeline(arm.features, estimator), params, scoring=SCORING, refit='mae',
                cv=cv, n_jobs=1, error_score='raise',
            ).fit(X, y)
            searches[model_name] = search
            for index, params in enumerate(search.cv_results_['params']):
                cv_results.append({
                    'experiment': name, 'model': model_name,
                    'params': json.dumps(params, sort_keys=True),
                    'chosen': index == search.best_index_, **_fold_metrics(search, index),
                })
        winner = min((key for key in searches if key != 'baseline'),
                     key=lambda key: -searches[key].best_score_)
        fitted[name] = searches, winner
        protocol[name] = {
            'features': arm.features, 'train': arm.train.tolist(), 'test': arm.test.tolist(),
            'selected_nonbaseline': winner,
            'cv': [{'fit': arm.train[fit].tolist(), 'validation': arm.train[val].tolist()}
                   for fit, val in cv],
        }
        importances.extend(
            {'experiment': name, 'model': winner, **row}
            for row in _training_importance(searches[winner].best_estimator_, X, y, cv)
        )

    for name, arm in arms.items():
        searches, winner = fitted[name]
        scores = frame.loc[arm.test, TARGET].to_numpy()
        grades = frame.loc[arm.test, 'grade'].to_numpy()
        for model_name, search in searches.items():
            prediction = search.predict(frame.loc[arm.test, arm.features])
            scores_cv = {key: value for key, value in _fold_metrics(search, search.best_index_).items()
                         if key.startswith('cv_')}
            results.append({
                'experiment': name, 'model': model_name, 'selected_nonbaseline': model_name == winner,
                'n_train': len(arm.train), 'n_test': len(arm.test),
                'params': json.dumps(search.best_params_, sort_keys=True),
                **scores_cv, **metrics(scores, prediction),
            })
            for grade in np.unique(grades):
                mask = grades == grade
                grade_results.append({
                    'experiment': name, 'model': model_name, 'grade': grade, 'n': mask.sum(),
                    **metrics(scores[mask], prediction[mask]),
                })
            predictions.append(pd.DataFrame({
                'experiment': name, 'model': model_name, 'row': arm.test, 'grade': grades,
                'actual': scores, 'predicted': prediction, 'residual': scores - prediction,
            }))

    results = pd.DataFrame(results)
    paired_without = results.loc[results.experiment.eq('paired_no_previous')].set_index('model')
    paired_with = results.loc[results.experiment.eq('paired_with_previous')].set_index('model')
    test_metrics = ['mae', 'rmse', 'r2']
    deltas = (paired_with[test_metrics] - paired_without[test_metrics]).add_prefix('delta_')
    tables = {
        'metrics': results, 'grade_metrics': pd.DataFrame(grade_results),
        'predictions': pd.concat(predictions, ignore_index=True),
        'cv_results': pd.DataFrame(cv_results), 'importance': pd.DataFrame(importances),
        'paired_deltas': deltas.reset_index(),
    }
    manifest = {
        'provenance': 'synthetic', 'data_sha256': checksum, 'seed': SEED, 'folds': FOLDS,
        'n_rows': len(frame), 'xgboost': xgboost_status, 'arms': protocol,
        'versions': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                     'numpy': np.__version__, 'pandas': pd.__version__},
    }

    from .comparison_report import write_report, plot_comparison

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        directory = Path(staging) / 'results'
        directory.mkdir()
        for filename, table in tables.items():
            table.to_csv(directory / f'{filename}.csv', index=False)
        (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        write_report(directory, tables, manifest)
        plot_comparison(directory, tables)
        directory.rename(output)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT, help='New experiment directory')
    args = parser.parse_args()
    try:
        results = run(output=args.output)
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    print(results[['experiment', 'model', 'cv_mae_mean', 'mae', 'rmse', 'r2']].to_string(index=False))
    print(f'Wrote synthetic experiment results to {args.output}')


if __name__ == '__main__':
    main()
