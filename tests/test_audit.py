"""Scientific invariants audited independently of reported test performance."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate, train_test_split
from student_performance.data import FEATURES, SEED, generate
from student_performance.models import pipeline, predict
from student_performance.research import run


def test_imputation_and_encoding_fit_inside_each_cv_fold():
    data = pd.DataFrame({'sleep_hours': [4., 5., np.nan, 8., 10., 12.],
                         'sector': ['A', 'A', None, 'B', 'B', 'C']})
    data['sector'] = data.sector.fillna(np.nan)
    cv = KFold(3, shuffle=True, random_state=SEED)
    fitted = cross_validate(pipeline(['sleep_hours', 'sector'], LinearRegression()),
                            data, np.arange(6.), cv=cv, return_estimator=True)
    for estimator, (train, validation) in zip(fitted['estimator'], cv.split(data)):
        preprocessing = estimator['preprocess']
        assert preprocessing.named_transformers_['numeric']['impute'].statistics_[0] == data.sleep_hours.iloc[train].median()
        encoded = preprocessing.named_transformers_['categorical']['encode'].categories_[0]
        assert set(encoded) == set(data.sector.iloc[train].dropna())
        assert set(train).isdisjoint(validation)
        assert np.isfinite(estimator.predict(data.iloc[validation])).all()


def test_grade8_prediction_and_structural_exclusion():
    d = generate(120)
    features = [f for f in FEATURES if f != 'previous_score']
    estimator = pipeline(features, LinearRegression()).fit(d[features], d.next_score)
    bundle = {'experiment': 'no_previous', 'features': features, 'pipeline': estimator}
    g8 = d.loc[d.grade.eq(8), FEATURES]
    assert g8.previous_score.isna().all()
    assert 'previous_score' not in estimator.feature_names_in_
    assert np.isfinite(predict(bundle, g8)).all()
    bundle['experiment'] = 'all_features'
    with pytest.raises(ValueError, match='grade 9'):
        predict(bundle, g8)


def test_all_missing_predictors_are_supported():
    d = generate(120)
    d['sleep_hours'] = np.nan
    d['sector'] = np.nan
    p = pipeline(['sleep_hours', 'sector'], DummyRegressor()).fit(d, d.next_score)
    assert np.isfinite(p.predict(d)).all()


def test_test_outcomes_cannot_change_fits_or_selection(tmp_path, monkeypatch):
    import student_performance.research as research
    import student_performance.visuals as visuals
    monkeypatch.setattr(research, 'candidates', lambda: {
        'baseline': (DummyRegressor(), {}), 'linear': (LinearRegression(), {})})
    monkeypatch.setattr(visuals, 'plot_results', lambda *args: None)
    d = generate(160)
    _, test = train_test_split(np.arange(len(d)), test_size=.2, random_state=SEED, stratify=d.grade)
    changed = d.copy()
    changed.loc[test, 'next_score'] = 300 - changed.loc[test, 'next_score']
    first = run(d, tmp_path / 'first')
    second = run(changed, tmp_path / 'second')
    pd.testing.assert_frame_equal(first[['experiment', 'model', 'selected', 'cv_mae', 'train_mae']],
                                  second[['experiment', 'model', 'selected', 'cv_mae', 'train_mae']])
    for experiment in ['no_previous', 'previous_only', 'all_features']:
        a = joblib.load(tmp_path / 'first' / f'{experiment}.joblib')
        b = joblib.load(tmp_path / 'second' / f'{experiment}.joblib')
        np.testing.assert_array_equal(a['pipeline'].predict(d[a['features']]), b['pipeline'].predict(d[b['features']]))
    manifest = json.loads((tmp_path / 'first/manifest.json').read_text())
    master = manifest['splits']['no_previous']
    assert set(master['train']) | set(master['test']) == set(range(len(d)))
    eligible = set(d.index[d.grade.ge(9) & d.previous_score.notna()])
    for arm in ['previous_only', 'all_features']:
        split = manifest['splits'][arm]
        assert set(split['train']) == set(master['train']) & eligible
        assert set(split['test']) == set(master['test']) & eligible


@pytest.mark.parametrize('folds', [0, 1, 2.5, True])
def test_invalid_fold_counts(tmp_path, folds):
    with pytest.raises(ValueError, match='folds'):
        run(generate(80), tmp_path, folds=folds)
