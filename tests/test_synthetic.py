import hashlib

import pandas as pd
import pytest

from student_performance.data import FEATURES, validate
from student_performance.synthetic import CSV_NAME, REPORT_NAME, export


def test_synthetic_export_is_reproducible_and_valid(tmp_path):
    first = tmp_path / 'first'
    second = tmp_path / 'second'
    export(first)
    export(second)
    for filename in (CSV_NAME, REPORT_NAME):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()

    frame = pd.read_csv(first / CSV_NAME)
    assert list(frame) == [*FEATURES, 'next_score', 'data_source']
    assert frame['data_source'].eq('synthetic').all()
    data = validate(frame.drop(columns='data_source'))
    assert data.grade.value_counts().sort_index().to_dict() == dict.fromkeys(range(8, 12), 250)
    assert data.loc[data.grade.eq(8), 'previous_score'].isna().all()

    behavior = data.dropna(subset=['study_hours_per_week', 'study_days_per_week'])
    assert behavior.study_days_per_week.eq(0).equals(behavior.study_hours_per_week.eq(0))
    practice = data.dropna(subset=['study_days_per_week', 'practice_frequency'])
    assert practice.loc[practice.practice_frequency.eq('daily'), 'study_days_per_week'].eq(7).all()
    consistency = data.dropna(subset=['study_days_per_week', 'study_consistency'])
    assert consistency.loc[consistency.study_consistency.eq('high'), 'study_days_per_week'].ge(5).all()

    hours, scores = data.study_hours_per_week, data.next_score
    assert 0.05 < hours.corr(scores) < 0.35
    assert 0.35 < data.previous_score.corr(scores) < 0.75
    assert (hours.ge(18) & scores.between(110, 179)).sum() >= 10
    assert (hours.le(7) & scores.ge(190)).sum() >= 10

    report = (first / REPORT_NAME).read_text(encoding='utf-8')
    for heading in ('Numeric descriptive statistics', 'Missing values', 'Feature and target distributions',
                    'Pearson correlation matrix', 'Study time and score overlap'):
        assert f'## {heading}' in report
    assert hashlib.sha256((first / CSV_NAME).read_bytes()).hexdigest() in report


@pytest.mark.parametrize('occupied', [CSV_NAME, REPORT_NAME])
def test_existing_file_is_preserved(tmp_path, occupied):
    existing_contents = b'existing file\n'
    (tmp_path / occupied).write_bytes(existing_contents)
    with pytest.raises(FileExistsError):
        export(tmp_path)
    assert list(tmp_path.iterdir()) == [tmp_path / occupied]
    assert (tmp_path / occupied).read_bytes() == existing_contents
