"""Export a labeled synthetic cohort and its descriptive report."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CATEGORIES, FEATURES, NUMERIC, SEED, generate

ROWS = 1000
OUTPUT = Path('artifacts/synthetic')
CSV_NAME = 'synthetic_students.csv'
REPORT_NAME = 'synthetic_students_summary.md'
TARGET = 'next_score'
BIN_EDGES = {
    'study_hours_per_week': [0, 5, 10, 15, 20, 30, 45, 60],
    'sleep_hours': [0, 5, 6, 7, 8, 9, 10, 14],
    'attendance': [0, 60, 70, 80, 90, 95, 100],
    'previous_score': [0, 50, 100, 150, 200, 250, 300],
    TARGET: [0, 50, 100, 150, 200, 250, 300],
}


def _table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    return '\n'.join(lines)


def _distributions(frame):
    for field in [*FEATURES, TARGET]:
        observed = frame[field].dropna()
        if field in BIN_EDGES:
            edges = BIN_EDGES[field]
            counts, _ = np.histogram(observed, bins=edges)
            labels = [
                f'[{left}, {right}{"]" if right == edges[-1] else ")"}'
                for left, right in zip(edges, edges[1:])
            ]
        else:
            if field in CATEGORIES:
                labels = CATEGORIES[field]
            else:
                low, high = NUMERIC[field]
                labels = range(low, high + 1)
            counts = observed.value_counts().reindex(labels, fill_value=0)
        for label, count in zip(labels, counts):
            share = f'{100 * count / len(observed):.2f}%' if len(observed) else 'NA'
            yield field, label, count, share


def _format_number(value):
    return f'{value:.2f}' if pd.notna(value) else 'NA'


def _summary(frame, csv_sha256):
    numeric = frame[[*NUMERIC, TARGET]]
    stats = numeric.describe().T
    descriptive = [
        (field, int(row['count']), *(_format_number(value) for value in row.iloc[1:]))
        for field, row in stats.iterrows()
    ]
    missing = [
        (field, count, f'{100 * count / len(frame):.2f}%')
        for field, count in frame.isna().sum().items()
    ]
    correlations = numeric.corr()
    correlation_rows = [
        (field, *(_format_number(value) for value in row))
        for field, row in correlations.iterrows()
    ]

    hours = frame.study_hours_per_week
    scores = frame[TARGET]
    high_study = hours.ge(18)
    low_study = hours.le(7)
    high_study_moderate_score = (high_study & scores.between(110, 179)).sum()
    low_study_high_score = (low_study & scores.ge(190)).sum()

    sections = [
        '# Synthetic student data summary',
        f'All {len(frame):,} records are synthetic. Random seed `{SEED}`. '
        'These descriptive results do not establish accuracy on real students.',
        f'CSV SHA-256 `{csv_sha256}`',
        '## Numeric descriptive statistics',
        _table(
            ['Field', 'Count', 'Mean', 'SD', 'Min', '25th percentile', 'Median', '75th percentile', 'Max'],
            descriptive,
        ),
        '## Missing values',
        'Percentages use all rows. Previous scores are structurally blank for grade 8.',
        _table(['Field', 'Missing count', 'Missing %'], missing),
        '## Feature and target distributions',
        'Percentages use nonmissing values for each field. For numeric intervals, a square '
        'bracket includes the endpoint and a parenthesis excludes it.',
        _table(['Field', 'Value or interval', 'Count', '% of observed'], _distributions(frame)),
        '## Pearson correlation matrix',
        'Includes numeric fields and the target. Each pair uses rows observed for both fields, '
        'so correlations with previous scores use grades 9–11. Category labels and provenance '
        'are excluded.',
        _table(['Field', *numeric.columns], correlation_rows),
        '## Study time and score overlap',
        f'- {high_study_moderate_score} of {high_study.sum()} students with at least 18 study hours '
        'per week scored 110–179.\n'
        f'- {low_study_high_score} of {low_study.sum()} students with at most 7 study hours '
        'per week scored at least 190.',
    ]
    return '\n\n'.join(sections) + '\n'


def export(output):
    """Create both synthetic artifacts, refusing to overwrite either destination."""
    frame = generate(ROWS, seed=SEED, coherent_behavior=True)
    frame = frame.assign(data_source='synthetic')
    csv = frame.to_csv(index=False, lineterminator='\n')
    summary = _summary(frame, hashlib.sha256(csv.encode('utf-8')).hexdigest())

    output.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for filename, contents in [(CSV_NAME, csv), (REPORT_NAME, summary)]:
            path = output / filename
            with path.open('x', encoding='utf-8', newline='') as stream:
                created.append(path)
                stream.write(contents)
    except OSError:
        for path in created:
            path.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = Path.cwd() / OUTPUT
    if output.resolve() != output:
        parser.error(f'Expected a regular synthetic output directory at {OUTPUT}')
    try:
        export(output)
    except FileExistsError as error:
        parser.exit(1, f'Export stopped because the destination exists: {error.filename}\n')
    print(f'Wrote {ROWS:,} synthetic rows to {OUTPUT / CSV_NAME}')
    print(f'Wrote the descriptive report to {OUTPUT / REPORT_NAME}')


if __name__ == '__main__':
    main()
