"""Independently verify a completed synthetic run; run from the repository root."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from student_performance.data import FEATURES, generate, validate
from student_performance.models import metrics, predict


def verify(output):
    out = Path(output)
    manifest = json.loads((out / 'manifest.json').read_text())
    if manifest['provenance'] != 'synthetic':
        raise ValueError('This public audit verifier accepts synthetic runs only')
    data = validate(pd.read_csv(out / 'SYNTHETIC_data.csv'))
    pd.testing.assert_frame_equal(data, generate(len(data), manifest['seed']), check_exact=False)
    results = pd.read_csv(out / 'metrics.csv')
    if len(results) != 12:
        raise AssertionError('Expected four models in each of three experiments')
    master = manifest['splits']['no_previous']
    assert set(master['train']).isdisjoint(master['test'])
    assert set(master['train']) | set(master['test']) == set(range(len(data)))
    assert manifest['splits']['previous_only'] == manifest['splits']['all_features']
    eligible = set(data.index[data.grade.ge(9) & data.previous_score.notna()])
    checks = []
    for experiment, split in manifest['splits'].items():
        train, test = split['train'], split['test']
        if experiment != 'no_previous':
            assert set(train) == set(master['train']) & eligible
            assert set(test) == set(master['test']) & eligible
        bundle = joblib.load(out / f'{experiment}.joblib')
        assert 'next_score' not in bundle['features']
        if experiment == 'no_previous':
            assert 'previous_score' not in bundle['features']
        actual = data.loc[test, 'next_score']
        predictions = predict(bundle, data.loc[test, FEATURES])
        group = results[results.experiment.eq(experiment)]
        selected = group[group.selected].iloc[0]
        assert selected.model == manifest['selections'][experiment]
        nonbaseline = group[group.model.ne('baseline')]
        assert selected.model == nonbaseline.loc[nonbaseline.cv_mae.idxmin(), 'model']
        for name, value in metrics(actual, predictions).items():
            np.testing.assert_allclose(selected[name], value, rtol=1e-10, atol=1e-10)
        baseline = group[group.model.eq('baseline')].iloc[0]
        for name, value in metrics(actual, np.full(len(test), data.loc[train, 'next_score'].mean())).items():
            np.testing.assert_allclose(baseline[name], value, rtol=1e-10, atol=1e-10)
        for model in group.model:
            cv = pd.read_csv(out / f'{experiment}_{model}_cv.csv')
            assert cv.mean_test_score.notna().all()
            assert len(cv) == (4 if model in {'random_forest', 'gradient_boosting'} else 1)
        checks.append({'experiment': experiment, 'n_train': len(train), 'n_test': len(test),
                       'selected_model': selected.model, 'verified': True})
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', default='artifacts/audit_synthetic')
    verify(parser.parse_args().output)
