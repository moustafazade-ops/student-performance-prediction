import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from student_performance import comparison
from student_performance.data import generate


def test_comparison_uses_paired_training_folds_and_untouched_holdout(tmp_path, monkeypatch):
    source = tmp_path / 'synthetic.csv'
    output = tmp_path / 'experiment'
    generate(160, coherent_behavior=True).assign(data_source='synthetic').to_csv(source, index=False)
    original = source.read_bytes()
    models = {
        'baseline': (DummyRegressor(strategy='mean'), {}),
        'ridge': (Ridge(), {'model__alpha': [1.0, 10.0]}),
    }
    monkeypatch.setattr(comparison, '_models', lambda: (models, {'included': False, 'reason': 'test'}))

    results = comparison.run(source, output)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert len(results) == 6
    assert source.read_bytes() == original
    assert manifest['data_sha256'] == hashlib.sha256(original).hexdigest()
    master = manifest['arms']['all_grades_no_previous']
    no_previous = manifest['arms']['paired_no_previous']
    with_previous = manifest['arms']['paired_with_previous']
    assert len(master['train']) == 128 and len(master['test']) == 32
    assert no_previous['train'] == with_previous['train']
    assert no_previous['test'] == with_previous['test']
    assert no_previous['cv'] == with_previous['cv']
    assert set(with_previous['features']) - set(no_previous['features']) == {'previous_score'}
    for arm in manifest['arms'].values():
        assert {'next_score', 'data_source'}.isdisjoint(arm['features'])
        assert set(arm['train']).isdisjoint(arm['test'])
        seen = []
        for fold in arm['cv']:
            assert set(fold['fit']).isdisjoint(fold['validation'])
            assert set(fold['fit']) | set(fold['validation']) == set(arm['train'])
            seen.extend(fold['validation'])
        assert len(arm['cv']) == 5
        assert sorted(seen) == sorted(arm['train'])

    grade_scores = pd.read_csv(output / 'grade_metrics.csv')
    all_grades = grade_scores.experiment.eq('all_grades_no_previous')
    assert set(grade_scores.loc[all_grades, 'grade']) == {8, 9, 10, 11}
    assert set(grade_scores.loc[~all_grades, 'grade']) == {9, 10, 11}
    cv_scores = pd.read_csv(output / 'cv_results.csv')
    mae_folds = cv_scores[[f'fold_{fold}_mae' for fold in range(1, 6)]]
    np.testing.assert_allclose(cv_scores.cv_mae_mean, mae_folds.mean(axis=1))
    np.testing.assert_allclose(cv_scores.cv_mae_sd, mae_folds.std(axis=1, ddof=0))
    assert len(list((output / 'figures').glob('*.png'))) == 4
    assert len(list((output / 'figures').glob('*.pdf'))) == 4
    assert 'hypothetical simulation assumptions' in (output / 'REPORT.md').read_text()


def test_comparison_rejects_nonsynthetic_rows(tmp_path):
    source = tmp_path / 'mixed.csv'
    frame = generate(80).assign(data_source='synthetic')
    frame.loc[0, 'data_source'] = 'unknown'
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match='synthetic on every row'):
        comparison.run(source, tmp_path / 'experiment')
