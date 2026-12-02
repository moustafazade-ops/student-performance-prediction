import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn

from student_performance import frozen_ridge
from student_performance import real_evaluation as evaluation
from student_performance.data import FEATURES, generate
from student_performance.models import metrics


class PredictionOnly:
    def predict(self, frame):
        assert list(frame.columns) == FEATURES
        assert frame.sector.eq('Azerbaijani').all()
        assert frame.previous_score.tolist() == [101.0, 102.0]
        return np.array([100.0, 150.0])


@pytest.fixture
def private(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path('data/private')
    path.mkdir(parents=True)
    return path


def test_private_join_and_prediction_only_outputs(private, monkeypatch):
    # Temporary synthetic test fixtures exercise the real-input contract.
    survey = generate(80).loc[:, evaluation.SURVEY].head(5).copy()
    survey['grade'] = [9, 10, 8, 11, 11]
    survey['sector'] = [' aZERBAIJANI '] * 5
    survey['student_id'] = ['001', '1', '002', '003', '004']
    survey.to_csv(private / 'survey.csv', index=False)
    pd.DataFrame({
        'student_id': ['1', '001', '002', '003', '555'],
        'previous_score': ['102', '101', 'NA', '105', '80'],
        'next_score': ['140', '120', '107', '', '100'],
    }).to_csv(private / 'exams.csv', index=False)
    monkeypatch.setattr(evaluation, 'load_frozen', lambda: (PredictionOnly(), {'model_sha256': 'fixture'}))

    output = private / 'run'
    summary = evaluation.evaluate(output, survey=private / 'survey.csv', exams=private / 'exams.csv')
    assert summary == json.loads((output / 'summary.json').read_text())
    assert summary['linkage'] == {
        'mode': 'anonymous_id_join', 'survey_without_exam_row': 1, 'exam_rows_without_survey': 1,
    }
    assert summary['cohort'] == {
        'survey_rows': 5, 'excluded_grade_8': 1, 'excluded_missing_previous_score': 1,
        'excluded_missing_next_score_after_prior_score_screen': 1, 'n_evaluated': 2,
    }
    assert summary['mae'] == 15
    assert summary['rmse'] == pytest.approx(np.sqrt(250))
    assert summary['r2'] == pytest.approx(-1.5)
    errors = pd.read_csv(output / 'prediction_errors.csv')
    assert errors.to_dict('list') == {'prediction_error': [20, -10], 'absolute_error': [20, 10]}
    assert output.stat().st_mode & 0o777 == 0o700
    assert (output / 'prediction_errors.csv').stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        evaluation.evaluate(output, survey=private / 'survey.csv', exams=private / 'exams.csv')


def test_linked_input_and_missing_outcomes(private, monkeypatch):
    frame = generate(80).head(1).assign(grade=10, previous_score=120.0, next_score=np.nan)
    frame.to_csv(private / 'linked.csv', index=False)
    monkeypatch.setattr(evaluation, 'load_frozen', lambda: (None, {'model_sha256': 'fixture'}))
    summary = evaluation.evaluate(private / 'empty', linked=private / 'linked.csv')
    assert summary['cohort']['n_evaluated'] == 0
    assert summary['mae'] is summary['rmse'] is summary['r2'] is None
    assert pd.read_csv(private / 'empty/prediction_errors.csv').empty


def test_private_inputs_enforce_location_schema_and_unique_ids(private):
    linked = private / 'linked.csv'
    frame = generate(80).head(2)
    with pytest.raises(ValueError, match='data/private'):
        evaluation.evaluate(Path('artifacts/test-results'), linked=linked)
    (private / 'escape').symlink_to(Path.cwd(), target_is_directory=True)
    with pytest.raises(ValueError, match='data/private'):
        evaluation._prepare(linked=private / 'escape/linked.csv', survey=None, exams=None)
    frame.assign(student_id=['token', ' token ']).to_csv(linked, index=False)
    with pytest.raises(ValueError, match='Duplicate anonymous'):
        evaluation._prepare(linked=linked, survey=None, exams=None)
    frame.assign(unexpected='fixture').to_csv(linked, index=False)
    with pytest.raises(ValueError, match='documented input schema'):
        evaluation._prepare(linked=linked, survey=None, exams=None)
    frame.assign(attendance='101').to_csv(linked, index=False)
    with pytest.raises(ValueError, match='attendance'):
        evaluation._prepare(linked=linked, survey=None, exams=None)


@pytest.mark.parametrize('actual', [[0.1], [0.1, 0.1, 0.1]])
def test_constant_or_single_outcome_has_no_r2(actual):
    assert metrics(actual, [0] * len(actual))['r2'] is None


def test_frozen_loader_rejects_changed_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(frozen_ridge, 'DIRECTORY', tmp_path)
    metadata = {
        'provenance': 'synthetic', 'experiment': frozen_ridge.ARM, 'alpha': frozen_ridge.ALPHA,
        'features': FEATURES, 'reference_sha256': frozen_ridge.REFERENCES,
        'n_train': frozen_ridge.N_TRAIN, 'sklearn_version': sklearn.__version__,
        'model_sha256': 'unmatched hash',
    }
    (tmp_path / 'model.json').write_text(json.dumps(metadata), encoding='utf-8')
    (tmp_path / 'ridge.joblib').write_bytes(b'fixture')
    with pytest.raises(ValueError, match='checksum is invalid'):
        frozen_ridge.load_frozen()
