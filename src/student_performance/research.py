"""One prespecified split; training-only selection and diagnostic analyses."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, learning_curve
from sklearn.inspection import permutation_importance
from .data import FEATURES, SEED, generate, validate
from .models import candidates, pipeline, metrics

def run(frame, output, provenance='synthetic', folds=3):
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError('folds must be an integer of at least 2')
    validate(frame)
    if provenance not in {'synthetic', 'real-local'}:
        raise ValueError('Explicit provenance required')
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    frame = frame.reset_index(drop=True)
    if frame.groupby('grade').size().min() < 20:
        raise ValueError('At least 20 rows per represented grade required')
    train, test = train_test_split(np.arange(len(frame)), test_size=.2, random_state=SEED, stratify=frame.grade)
    eligible = frame.grade.ge(9) & frame.previous_score.notna()
    experiments = {'no_previous': [c for c in FEATURES if c != 'previous_score'],
                   'previous_only': ['previous_score'], 'all_features': FEATURES}
    rows, grades, errors, selections, importances = [], [], [], {}, []
    splits = {}
    cv = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    for experiment, features in experiments.items():
        tr = train if experiment == 'no_previous' else train[eligible.iloc[train]]
        te = test if experiment == 'no_previous' else test[eligible.iloc[test]]
        if len(tr) < folds * 5 or len(te) < 2:
            raise ValueError('Insufficient eligible observations')
        splits[experiment] = {'train': tr.tolist(), 'test': te.tolist()}
        X, y = frame.loc[tr, features], frame.loc[tr, 'next_score']
        fitted = {}
        for name, (estimator, grid) in candidates().items():
            search = GridSearchCV(pipeline(features, estimator), grid, cv=cv,
                scoring='neg_mean_absolute_error', return_train_score=True, n_jobs=1, error_score='raise')
            search.fit(X, y)
            fitted[name] = search
        # Freeze selection before any test predictions or test diagnostics.
        winner = min((n for n in fitted if n != 'baseline'), key=lambda n: -fitted[n].best_score_)
        selections[experiment] = winner
        for name, search in fitted.items():
            model = search.best_estimator_
            prediction = model.predict(frame.loc[te, features])
            best = search.best_index_
            rows.append(dict(experiment=experiment, model=name, selected=name == winner,
                n_train=len(tr), n_test=len(te), cv_mae=-search.best_score_,
                cv_mae_sd=search.cv_results_['std_test_score'][best],
                cv_train_mae=-search.cv_results_['mean_train_score'][best],
                train_mae=metrics(y, model.predict(X))['mae'],
                **metrics(frame.loc[te, 'next_score'], prediction)))
            pd.DataFrame(search.cv_results_).to_csv(out / f'{experiment}_{name}_cv.csv', index=False)
        model = fitted[winner].best_estimator_
        bundle = dict(pipeline=model, features=features, experiment=experiment,
                      provenance=provenance, seed=SEED, sklearn_version=sklearn.__version__)
        joblib.dump(bundle, out / f'{experiment}.joblib')
        prediction = model.predict(frame.loc[te, features])
        for g in sorted(frame.grade.unique()):
            mask = frame.loc[te, 'grade'].to_numpy() == g
            if mask.sum() >= 20:
                grades.append(dict(experiment=experiment, grade=int(g), n=int(mask.sum()),
                    **metrics(frame.loc[te, 'next_score'].to_numpy()[mask], prediction[mask])))
        errors.append(pd.DataFrame({'experiment': experiment, 'row': te, 'grade': frame.loc[te, 'grade'].to_numpy(),
            'actual': frame.loc[te, 'next_score'].to_numpy(), 'predicted': prediction,
            'residual': frame.loc[te, 'next_score'].to_numpy() - prediction}))
        # Importance is a training CV diagnostic, leaving held-out test untouched for explanation.
        for fold, (fit_idx, val_idx) in enumerate(cv.split(X)):
            from sklearn.base import clone
            local = clone(model).fit(X.iloc[fit_idx], y.iloc[fit_idx])
            importance = permutation_importance(local, X.iloc[val_idx], y.iloc[val_idx],
                scoring='neg_mean_absolute_error', n_repeats=5, random_state=SEED)
            importances.extend(dict(experiment=experiment, fold=fold, feature=f, importance=float(v))
                               for f, v in zip(features, importance.importances_mean))
        sizes, train_scores, val_scores = learning_curve(model, X, y, cv=cv,
            train_sizes=[.3, .6, 1.], scoring='neg_mean_absolute_error', n_jobs=1, shuffle=True, random_state=SEED)
        pd.DataFrame({'n_train': sizes, 'train_mae': -train_scores.mean(axis=1),
                      'cv_mae': -val_scores.mean(axis=1)}).to_csv(out / f'{experiment}_learning.csv', index=False)
    results = pd.DataFrame(rows); results.to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(grades, columns=['experiment', 'grade', 'n', 'mae', 'rmse', 'r2']).to_csv(
        out / 'grade_metrics.csv', index=False)
    pd.concat(errors).to_csv(out / 'errors.csv', index=False)
    pd.DataFrame(importances).to_csv(out / 'importance.csv', index=False)
    manifest = dict(provenance=provenance, seed=SEED, folds=folds, selections=selections, splits=splits,
        data_sha256=hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
        versions={'python': platform.python_version(), 'sklearn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    from .visuals import plot_results
    plot_results(frame.iloc[train], out, provenance)
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='artifacts/synthetic')
    parser.add_argument('--rows', type=int, default=1200)
    parser.add_argument('--real-csv', type=Path)
    args = parser.parse_args()
    if args.real_csv:
        if 'private' not in args.real_csv.parts or 'private' not in Path(args.output).parts:
            parser.error('Real inputs and outputs must be under a private directory')
        frame = pd.read_csv(args.real_csv); provenance = 'real-local'
    else:
        frame = generate(args.rows); provenance = 'synthetic'
        Path(args.output).mkdir(parents=True, exist_ok=True)
        frame.to_csv(Path(args.output) / 'SYNTHETIC_data.csv', index=False)
    print(run(frame, args.output, provenance).to_string(index=False))

if __name__ == '__main__':
    main()
