"""Freeze the Ridge configuration from the approved synthetic comparison."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .data import FEATURES
from .models import pipeline

DIRECTORY = Path('artifacts/synthetic_frozen_ridge')
ARM = 'paired_with_previous'
ALPHA = 10.0
N_TRAIN = 570
REFERENCES = {
    'dataset': 'e6dd2dc530e0b58226c0ddfca0dfd37f16ddf6a199904d02c14c3402a6a5c1b6',
    'manifest': 'b2b61a997e51e662ea997f69625a912f5327fafa8cae93720d1d86452c1dac6e',
    'predictions': '412fede7d5f6dd609b25d7d04e2bd0c55336062e41199ba2001505a93264256e',
}


def _sha256(contents):
    return hashlib.sha256(contents).hexdigest()


def _reference(path, key):
    contents = path.read_bytes()
    if _sha256(contents) != REFERENCES[key]:
        raise ValueError(f'The {key} differs from the approved synthetic experiment')
    return contents


def freeze():
    """Rebuild the approved full-training refit using synthetic input only."""
    from .comparison import INPUT, OUTPUT
    from .data import validate

    if DIRECTORY.exists():
        raise FileExistsError('The frozen model directory already exists')
    manifest = json.loads(_reference(OUTPUT / 'manifest.json', 'manifest'))
    if manifest['versions']['sklearn'] != sklearn.__version__:
        raise ValueError('Use the approved scikit-learn version to freeze the model')
    frame = pd.read_csv(BytesIO(_reference(INPUT, 'dataset')))
    if not frame.pop('data_source').eq('synthetic').all():
        raise ValueError('Expected synthetic training data')
    validate(frame)
    reference = pd.read_csv(BytesIO(_reference(OUTPUT / 'predictions.csv', 'predictions')))

    split = manifest['arms'][ARM]
    train, test = split['train'], split['test']
    if len(train) != N_TRAIN:
        raise ValueError('Unexpected training sample size in approved manifest')
    model = pipeline(FEATURES, Ridge(alpha=ALPHA))
    model.fit(frame.loc[train, FEATURES], frame.loc[train, 'next_score'])
    expected = reference.loc[reference.experiment.eq(ARM) & reference.model.eq('ridge')]
    if expected['row'].tolist() != test or not np.allclose(
        model.predict(frame.loc[test, FEATURES]), expected.predicted, rtol=0, atol=1e-10,
    ):
        raise ValueError('Refitted Ridge predictions differ from the approved synthetic predictions')

    metadata = {
        'provenance': 'synthetic', 'experiment': ARM, 'alpha': ALPHA,
        'features': FEATURES, 'reference_sha256': REFERENCES, 'n_train': len(train),
        'sklearn_version': sklearn.__version__,
    }
    with tempfile.TemporaryDirectory(dir=DIRECTORY.parent) as temporary:
        staging = Path(temporary) / 'frozen'
        staging.mkdir(mode=0o700)
        bundle = staging / 'ridge.joblib'
        joblib.dump(model, bundle)
        metadata['model_sha256'] = _sha256(bundle.read_bytes())
        (staging / 'model.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        staging.rename(DIRECTORY)
    return metadata


def load_frozen():
    """Load only the project-generated bundle from its fixed local location."""
    metadata = json.loads((DIRECTORY / 'model.json').read_text(encoding='utf-8'))
    required = {
        'provenance': 'synthetic', 'experiment': ARM, 'alpha': ALPHA, 'features': FEATURES,
        'reference_sha256': REFERENCES, 'n_train': N_TRAIN, 'sklearn_version': sklearn.__version__,
    }
    if any(metadata.get(key) != value for key, value in required.items()):
        raise ValueError('The frozen model metadata does not match the approved model or environment')
    contents = (DIRECTORY / 'ridge.joblib').read_bytes()
    if _sha256(contents) != metadata.get('model_sha256'):
        raise ValueError('The frozen model checksum is invalid')
    model = joblib.load(BytesIO(contents))
    if (not isinstance(model, Pipeline) or not isinstance(model.named_steps.get('model'), Ridge)
            or model.named_steps['model'].alpha != ALPHA):
        raise ValueError('Expected the frozen Ridge pipeline')
    check_is_fitted(model)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError('The frozen model feature schema is invalid')
    return model, metadata


if __name__ == '__main__':
    freeze()
    print(f'Frozen synthetic Ridge model saved in {DIRECTORY}')
