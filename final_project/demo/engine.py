"""Single-image inference with the locked EVA-AD model.

Feature extraction is eva.features (unchanged); the classifier is the joblib file
written by experiments/final_holdout_evaluation.py and checked against LOCK.json.
"""
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from PIL import Image
from sklearn.neighbors import NearestNeighbors

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eva.features import ALL, Bank, Encoder  # noqa: E402

ART = ROOT / 'artifacts' / 'main'
HOLDOUT = ART / 'final_holdout'
BANKS = DEMO / 'banks'
SIZE = 224
IMAGE_SUFFIXES = ['.png', '.jpg', '.jpeg', '.bmp']
# The 12 categories of the main experiment (bottle, carpet, hazelnut were pilot).
CATEGORIES = ['cable', 'capsule', 'grid', 'leather', 'metal_nut', 'pill', 'screw',
              'tile', 'toothbrush', 'transistor', 'wood', 'zipper']


def read_json(path):
    return json.loads(Path(path).read_text())


def to_array(image):
    """Same preprocessing as eva.features.read, for an already opened image."""
    return np.asarray(image.convert('RGB').resize((SIZE, SIZE)))


def normal_train_split(category):
    """Return (bank paths, calibration paths) exactly as eva.run.extract does."""
    data = ROOT / read_json(ART / 'extraction.json')['data']
    paths = sorted(p for p in (data / category / 'train' / 'good').iterdir()
                   if p.suffix.lower() in IMAGE_SUFFIXES)
    np.random.default_rng(42).shuffle(paths)
    n = max(1, len(paths) // 5)
    return paths[n:], paths[:n]


def save_bank(bank, category):
    BANKS.mkdir(exist_ok=True)
    np.savez(BANKS / (category + '.npz'),
             patches=bank.nn._fit_X, emb=bank.emb,
             paths=np.array([str(Path(p).relative_to(ROOT)) for p in bank.paths]),
             tau=bank.tau, scale=bank.scale)


def load_bank(encoder, category):
    path = BANKS / (category + '.npz')
    if not path.exists():
        raise FileNotFoundError('No memory bank for %s. Run: python demo/build_banks.py' % category)
    with np.load(path, allow_pickle=False) as z:
        bank = Bank.__new__(Bank)  # skip re-extracting the reference images
        bank.enc = encoder
        bank.paths = [ROOT / str(p) for p in z['paths']]
        bank.nn = NearestNeighbors(n_neighbors=1).fit(z['patches'])
        bank.emb = z['emb']
        bank.tau = float(z['tau'])
        bank.scale = float(z['scale'])
    return bank


def adaptive_box(heat):
    """relative_0.7_all, as in experiments/final_holdout_evaluation.py."""
    norm = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
    mask = norm >= .7
    if not mask.any():
        mask.flat[np.argmax(heat)] = True
    y, x = np.where(mask)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


class Detector:
    def __init__(self, device=None):
        import torch
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        lock = read_json(HOLDOUT / 'LOCK.json')
        model_path = HOLDOUT / 'EVA_AD.joblib'
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != lock['models']['EVA_AD.joblib']:
            raise RuntimeError('EVA_AD.joblib does not match the hash in LOCK.json')
        if lock['features'] != ALL:
            raise RuntimeError('Feature list differs from LOCK.json')
        self.model = joblib.load(model_path)
        self.threshold = float(read_json(ART / 'detector_config.json')['threshold'])
        self.encoder = Encoder(read_json(ART / 'extraction.json')['mode'], device)
        self.device = device
        self.banks = {}
        self.lock = threading.Lock()

        features = pd.read_csv(ART / 'features.csv')
        dev = features[(features.split == 'dev') & features.category.isin(CATEGORIES)]
        # Context shown next to each feature value: the median normal development image.
        self.typical_normal = dev[dev.y == 0].groupby('category')[ALL].median()
        self.max_nearest = dev.groupby('category').nearest.max()

    def bank(self, category):
        if category not in self.banks:
            self.banks[category] = load_bank(self.encoder, category)
        return self.banks[category]

    def inspect(self, image_array, category):
        """image_array: uint8 224x224x3, from to_array()."""
        with self.lock:
            start = time.time()
            bank = self.bank(category)
            features, amap, fixed_box, reference = bank.extract(image_array, category)
            x = np.array([[features[k] for k in ALL]], dtype=float)
            score = float(self.model.predict_proba(x)[0, 1])
            contrib = self.model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0]
            seconds = time.time() - start
        heat = cv2.resize(amap.astype('float32'), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        return dict(
            category=category, score=score, threshold=self.threshold,
            flagged=score >= self.threshold, features=features,
            shap={k: float(v) for k, v in zip(ALL, contrib[:-1])},
            base_value=float(contrib[-1]), amap=amap, heat=heat, tau=bank.tau,
            fixed_box=[int(v) for v in fixed_box], box=adaptive_box(heat),
            reference=reference, seconds=seconds,
            # Farther from every normal reference than any development image was.
            unfamiliar=features['nearest'] > float(self.max_nearest[category]),
        )
