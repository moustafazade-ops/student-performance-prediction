import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from student_performance.data import generate, validate, FEATURES
from student_performance.models import pipeline, predict
from student_performance.research import run

def test_generator():
    a = generate(120)
    pd.testing.assert_frame_equal(a, generate(120))
    assert not a.equals(generate(120, seed=7))
    assert a.loc[a.grade.eq(8), 'previous_score'].isna().all()
    assert a.next_score.between(0, 300).all()

@pytest.mark.parametrize('kind', ['identifier', 'target', 'grade8', 'category', 'infinity', 'days'])
def test_reject_bad_data(kind):
    d = generate(120)
    if kind == 'identifier': d['student_name'] = 'private'
    if kind == 'target': d.loc[0, 'next_score'] = np.nan
    if kind == 'grade8': d.loc[d.grade.eq(8), 'previous_score'] = 10
    if kind == 'category': d.loc[0, 'sector'] = 'invalid'
    if kind == 'infinity': d.loc[0, 'sleep_hours'] = np.inf
    if kind == 'days': d.loc[0, 'study_days_per_week'] = 2.5
    with pytest.raises(ValueError): validate(d)

def test_preprocessing_fits_training_only():
    d = generate(120)
    d.loc[:59, 'sleep_hours'] = 6
    d.loc[60:, 'sleep_hours'] = 12
    p = pipeline(['sleep_hours'], DummyRegressor()).fit(d.iloc[:60], d.next_score.iloc[:60])
    imputer = p['preprocess'].named_transformers_['numeric']['impute']
    assert imputer.statistics_[0] == 6
    changed = d.iloc[60:].copy(); changed['sleep_hours'] = np.nan
    assert np.isfinite(p.predict(changed)).all()

def test_end_to_end(tmp_path):
    d = generate(160)
    result = run(d, tmp_path)
    assert len(result) == 12 and result.mae.notna().all()
    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    a, b = manifest['splits']['all_features'], manifest['splits']['previous_only']
    assert a == b
    for split in manifest['splits'].values():
        assert set(split['train']).isdisjoint(split['test'])
    for experiment, winner in manifest['selections'].items():
        candidates = result[(result.experiment == experiment) & (result.model != 'baseline')]
        assert candidates.loc[candidates.cv_mae.idxmin(), 'model'] == winner
    bundle = joblib.load(tmp_path / 'no_previous.joblib')
    values = predict(bundle, d[FEATURES])
    np.testing.assert_allclose(values, bundle['pipeline'].predict(d[bundle['features']]))
    assert (tmp_path / 'learning_curves.pdf').exists()
    assert len(pd.read_csv(tmp_path / 'errors.csv')) > 0
    grade_results = pd.read_csv(tmp_path / 'grade_metrics.csv')
    assert list(grade_results.columns) == ['experiment', 'grade', 'n', 'mae', 'rmse', 'r2']

def test_duplicate_columns_rejected():
    d = generate(80)
    duplicated = pd.concat([d, d[['grade']]], axis=1)
    with pytest.raises(ValueError, match='columns'):
        validate(duplicated)
