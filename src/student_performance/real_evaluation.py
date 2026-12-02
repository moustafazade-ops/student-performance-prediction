"""Evaluate the frozen synthetic Ridge model in a private local directory."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .data import CATEGORIES, FEATURES, NUMERIC, validate
from .frozen_ridge import load_frozen
from .models import metrics

PRIVATE = Path('data/private')
ID = 'student_id'
TARGET = 'next_score'
PRIOR = 'previous_score'
SURVEY = [field for field in FEATURES if field != PRIOR]
LINKED = [*FEATURES, TARGET]
LIMITATIONS = (
    'This is an external check of a frozen synthetic-trained model. Small convenience samples '
    'give unstable estimates and may have selective participation, linkage or prior-score '
    'coverage, and differences in exam scales or schools. Results apply only to the evaluated '
    'students. They do not establish general accuracy, fairness, or suitability for decisions.'
)


def _private_path(path):
    root = Path.cwd() / PRIVATE
    resolved = path.resolve()
    if root.resolve() != root or root not in resolved.parents:
        raise ValueError('Real inputs and outputs must stay within the local data/private directory')
    return resolved


def _read(path, expected, optional_id=False):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        allowed = [set(expected)]
        if optional_id:
            allowed.append(set(expected) | {ID})
        if len(header) != len(set(header)) or set(header) not in allowed:
            raise ValueError('CSV columns do not match the documented input schema')
        rows = []
        for row in reader:
            if row:
                if len(row) != len(header):
                    raise ValueError('A CSV row has the wrong number of fields')
                rows.append(row)
    if not rows:
        raise ValueError('Expected at least one data row per input CSV')
    frame = pd.DataFrame(rows, columns=header)
    if ID in frame:
        frame[ID] = frame[ID].str.strip()
        if not frame[ID].str.fullmatch(r'[A-Za-z0-9_-]{1,128}').all():
            raise ValueError('Anonymous student IDs must use 1–128 letters, digits, underscores or hyphens')
        if frame[ID].duplicated().any():
            raise ValueError('Duplicate anonymous student IDs require custodian review')
    return frame


def _clean_fields(frame):
    for field in frame.columns:
        if field == ID:
            continue
        values = frame[field].str.strip()
        values = values.mask(values.str.casefold().isin({'', 'na', 'n/a'}))
        if field in NUMERIC or field == TARGET:
            parsed = pd.to_numeric(values, errors='coerce')
            low, high = NUMERIC.get(field, (0, 300))
            if (values.notna() & ~parsed.between(low, high)).any():
                raise ValueError(f'Invalid value or range in {field}')
        else:
            levels = {value.casefold(): value for value in CATEGORIES[field]}
            parsed = values.str.casefold().map(levels).astype(object)
            if (values.notna() & parsed.isna()).any():
                raise ValueError(f'Unknown category in {field}')
        frame[field] = parsed
    return frame


def _prepare(*, linked, survey, exams):
    if linked is not None and survey is None and exams is None:
        frame = _clean_fields(_read(_private_path(linked), LINKED, optional_id=True))
        linkage = {'mode': 'prelinked'}
    elif linked is None and survey is not None and exams is not None:
        responses = _clean_fields(_read(_private_path(survey), [ID, *SURVEY]))
        scores = _clean_fields(_read(_private_path(exams), [ID, PRIOR, TARGET]))
        linkage = {
            'mode': 'anonymous_id_join',
            'survey_without_exam_row': int((~responses[ID].isin(scores[ID])).sum()),
            'exam_rows_without_survey': int((~scores[ID].isin(responses[ID])).sum()),
        }
        frame = responses.merge(scores, how='left', on=ID, validate='one_to_one', sort=False)
    else:
        raise ValueError('Supply either a linked CSV or both the survey and exam CSVs')

    frame = frame[LINKED]
    validate(frame[FEATURES], target=False)
    grade8 = frame.grade.eq(8)
    missing_prior = ~grade8 & frame[PRIOR].isna()
    missing_outcome = ~(grade8 | missing_prior) & frame[TARGET].isna()
    eligible = frame.loc[~(grade8 | missing_prior | missing_outcome)]
    flow = {
        'survey_rows': len(frame), 'excluded_grade_8': int(grade8.sum()),
        'excluded_missing_previous_score': int(missing_prior.sum()),
        'excluded_missing_next_score_after_prior_score_screen': int(missing_outcome.sum()),
        'n_evaluated': len(eligible),
    }
    return eligible, linkage, flow


def evaluate(output, *, linked=None, survey=None, exams=None):
    """Link, validate, and evaluate without fitting on any real rows."""
    output = _private_path(output)
    if output.exists():
        raise FileExistsError('Choose a new private output directory')
    model, metadata = load_frozen()
    frame, linkage, flow = _prepare(linked=linked, survey=survey, exams=exams)
    errors = pd.DataFrame(columns=['prediction_error', 'absolute_error'])
    scores = {'mae': None, 'rmse': None, 'r2': None}
    if len(frame):
        actual = frame[TARGET].to_numpy()
        predictions = model.predict(frame[FEATURES])
        residuals = actual - predictions
        scores = metrics(actual, predictions)
        errors = pd.DataFrame({'prediction_error': residuals, 'absolute_error': np.abs(residuals)})

    summary = {
        'provenance': 'real-local', 'model_provenance': 'approved-synthetic-ridge',
        'model_sha256': metadata['model_sha256'], 'linkage': linkage, 'cohort': flow, **scores,
        'r2_definition': 'Available only with at least two evaluated outcomes and nonconstant actual scores.',
        'limitations': LIMITATIONS,
    }
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / 'evaluation'
        staging.mkdir(mode=0o700)
        summary_path = staging / 'summary.json'
        errors_path = staging / 'prediction_errors.csv'
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        errors.to_csv(errors_path, index=False)
        for path in (summary_path, errors_path):
            path.chmod(0o600)
        staging.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--linked', type=Path)
    inputs.add_argument('--survey', type=Path)
    parser.add_argument('--exams', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        evaluate(args.output, linked=args.linked, survey=args.survey, exams=args.exams)
    except (ValueError, csv.Error) as exc:
        parser.error(str(exc) if not isinstance(exc, UnicodeError) else 'Expected UTF-8 CSV files')
    except OSError:
        parser.error('A required local file is unavailable or the output directory already exists')
    print('Evaluation complete. Review the outputs in the local private directory.')


if __name__ == '__main__':
    main()
