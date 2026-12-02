"""Explicit schema and independent simulation, never derived from real students."""
import numpy as np
import pandas as pd

SEED = 42
NUMERIC = {"grade": (8, 11), "study_hours_per_week": (0, 60),
           "study_days_per_week": (0, 7), "sleep_hours": (0, 14),
           "attendance": (0, 100), "previous_score": (0, 300)}
CATEGORIES = {"sector": ["Azerbaijani", "Russian"], "tutoring": ["no", "yes"],
              "practice_frequency": ["rarely", "weekly", "daily"],
              "study_consistency": ["low", "medium", "high"]}
FEATURES = list(NUMERIC) + list(CATEGORIES)

def validate(frame, target=True):
    """Reject identifiers, unknown fields, malformed values and structural violations."""
    expected = set(FEATURES + (["next_score"] if target else []))
    if not frame.columns.is_unique or set(frame.columns) != expected or frame.empty:
        raise ValueError("Expected exactly the documented columns and nonempty data")
    for col, (low, high) in {**NUMERIC, **({"next_score": (0, 300)} if target else {})}.items():
        values = frame[col]
        if not pd.api.types.is_numeric_dtype(values) or (~values.dropna().between(low, high)).any():
            raise ValueError(f"Invalid numeric range/type: {col}")
    if frame.grade.isna().any() or (frame.grade % 1 != 0).any():
        raise ValueError("Grade must be an integer 8–11")
    days = frame.study_days_per_week.dropna()
    if (days % 1 != 0).any():
        raise ValueError("Study days must be an integer")
    for col, levels in CATEGORIES.items():
        if not frame[col].dropna().isin(levels).all():
            raise ValueError(f"Unknown category: {col}")
    if frame.loc[frame.grade.eq(8), "previous_score"].notna().any():
        raise ValueError("Grade 8 previous_score must be missing")
    if target and frame.next_score.isna().any():
        raise ValueError("Missing outcomes cannot be imputed")
    return frame

def generate(n=1200, seed=SEED, *, coherent_behavior=False):
    """Generate a cohort, optionally using the export's joint study behavior model."""
    if n < 80:
        raise ValueError("Use at least 80 synthetic rows")
    rng = np.random.default_rng(seed)
    grade = np.resize(np.arange(8, 12), n); rng.shuffle(grade)
    aptitude = rng.normal(0, 1, n)
    if coherent_behavior:
        return _apply_missingness(_simulate_study_behaviors(rng, grade, aptitude), rng)

    consistency = rng.integers(0, 3, n)
    hours = np.clip(rng.normal(12 + 3 * consistency, 6, n), 0, 60)
    sleep = np.clip(rng.normal(7.5, 1, n), 3, 12)
    attendance = np.clip(rng.normal(89, 9, n), 30, 100)
    previous = np.clip(155 + 42 * aptitude + rng.normal(0, 18, n), 0, 300)
    practice = rng.integers(0, 3, n)
    tutoring = rng.integers(0, 2, n)
    score = np.clip(65 + 42 * aptitude + 2.2 * hours + .65 * attendance
                    + 6 * consistency + 5 * practice + 4 * tutoring
                    - 2 * (sleep - 8)**2 + rng.normal(0, 23, n), 0, 300)
    df = pd.DataFrame(dict(grade=grade, sector=rng.choice(CATEGORIES['sector'], n),
        study_hours_per_week=hours, study_days_per_week=np.clip(np.rint(hours / 4), 0, 7),
        sleep_hours=sleep, attendance=attendance, previous_score=previous,
        tutoring=np.array(CATEGORIES['tutoring'])[tutoring],
        practice_frequency=np.array(CATEGORIES['practice_frequency'])[practice],
        study_consistency=np.array(CATEGORIES['study_consistency'])[consistency], next_score=score))
    return _apply_missingness(df, rng)


def _simulate_study_behaviors(rng, grade, aptitude):
    n = len(grade)
    study_days = rng.binomial(7, rng.beta(4, 2.8, n))
    study_hours = np.clip(rng.gamma(2 * np.maximum(study_days, 1), 1.25), 0, 60)
    study_hours[study_days == 0] = 0
    completed_sessions = rng.binomial(study_days, 0.76)
    consistency = np.digitize(completed_sessions, [3, 5])
    practice_days = rng.binomial(study_days, rng.beta(2.2, 1.8, n))
    practice = np.digitize(practice_days, [1, 7])

    sleep = np.clip(rng.normal(7.5, 1, n), 3, 12)
    attendance = np.clip(rng.normal(89, 9, n), 30, 100)
    tutoring = rng.binomial(1, 0.35, n)
    sector = rng.choice(CATEGORIES['sector'], n)
    previous = np.clip(155 + 42 * aptitude + rng.normal(0, 22, n), 0, 300)
    score = np.clip(
        151 + 27 * aptitude + 1.10 * (study_hours - 10) + 0.42 * (attendance - 89)
        + 2.5 * consistency + 3 * practice + 4 * tutoring
        - 2 * (sleep - 8)**2 + rng.normal(0, 31, n),
        0, 300,
    )
    return pd.DataFrame({
        'grade': grade,
        'study_hours_per_week': study_hours,
        'study_days_per_week': study_days,
        'sleep_hours': sleep,
        'attendance': attendance,
        'previous_score': previous,
        'sector': sector,
        'tutoring': np.array(CATEGORIES['tutoring'])[tutoring],
        'practice_frequency': np.array(CATEGORIES['practice_frequency'])[practice],
        'study_consistency': np.array(CATEGORIES['study_consistency'])[consistency],
        'next_score': score,
    })


def _apply_missingness(df, rng):
    for col in FEATURES:
        if col != 'grade':
            df.loc[rng.random(len(df)) < .04, col] = np.nan
    df.loc[df.grade.eq(8), 'previous_score'] = np.nan
    return validate(df)
