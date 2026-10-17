"""All fitted preprocessing lives inside cross-validated pipelines."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .data import CATEGORIES, SEED, validate

def pipeline(features, model):
    numeric = [c for c in features if c not in CATEGORIES]
    categorical = [c for c in features if c in CATEGORIES]
    preprocessing = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
                              ('scale', StandardScaler())]), numeric),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
                                  ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical)])
    return Pipeline([('preprocess', preprocessing), ('model', model)])

def candidates():
    return {
        'baseline': (DummyRegressor(strategy='mean'), {}),
        'linear': (LinearRegression(), {}),
        'random_forest': (RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1),
                          {'model__max_depth': [6, None], 'model__min_samples_leaf': [3, 8]}),
        'gradient_boosting': (GradientBoostingRegressor(random_state=SEED),
                              {'model__n_estimators': [60, 100], 'model__max_depth': [2, 3]})}

def metrics(y, predictions):
    return {'mae': float(mean_absolute_error(y, predictions)),
            'rmse': float(np.sqrt(mean_squared_error(y, predictions))),
            'r2': float(r2_score(y, predictions)) if len(y) > 1 and np.var(y) > 0 else None}

def predict(bundle, frame):
    """Validate all feature fields; return raw scores (may exceed 0–300)."""
    validate(frame, target=False)
    if bundle['experiment'] != 'no_previous' and not (frame.grade.ge(9) & frame.previous_score.notna()).all():
        raise ValueError('This model requires grade 9–11 with an observed previous score')
    return bundle['pipeline'].predict(frame[bundle['features']])
