from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import json

ROOT = Path("artifacts/main")
OUT = ROOT / "oof_models"

FEATURES = [
    "visual_max", "semantic_score",
    "normal_similarity", "anomaly_similarity",
    "mean", "std", "p95", "top5",
    "area", "entropy", "components", "largest",
    "nearest", "topk", "local_distance",
    "local_global_ratio",
    "margin", "prompt_variance", "roi_gap",
    "disagreement"
]

PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    reg_lambda=1,
    eval_metric="logloss",
    random_state=42,
    n_jobs=4
)

df = pd.read_csv(ROOT / "features.csv")

dev = df[
    (df.split == "dev") &
    (~df.category.isin([
        "bottle", "carpet", "hazelnut"
    ]))
].reset_index(drop=True)

attr = pd.read_csv(
    ROOT / "oof_feature_attribution.csv"
)

assert set(dev.id) == set(attr.id)

dev = dev.merge(
    attr[["id", "fold", "probability"]],
    on="id",
    validate="one_to_one"
)

assert len(dev) == 1133
assert set(dev.fold) == set(range(5))

X = dev[FEATURES].to_numpy(dtype=float)
y = dev.y.to_numpy()

assert np.isfinite(X).all()

models = {}
manifest = []

for fold in range(5):

    tr = np.where(dev.fold != fold)[0]
    va = np.where(dev.fold == fold)[0]

    model = xgb.XGBClassifier(**PARAMS)
    model.fit(X[tr], y[tr])

    p = model.predict_proba(X[va])[:, 1]

    original = dev.iloc[va].probability.to_numpy()

    error = float(
        np.max(np.abs(p-original))
    )

    print(
        "Fold:", fold,
        "Train:", len(tr),
        "Validation:", len(va),
        "Max probability error:", error,
        flush=True
    )

    assert error < 1e-5, (
        f"Fold {fold} reconstruction mismatch"
    )

    models[fold] = model

    manifest.append({
        "fold": fold,
        "train_ids": dev.iloc[tr].id.tolist(),
        "validation_ids": dev.iloc[va].id.tolist(),
        "max_probability_error": error
    })

# Save only after all five folds pass.

OUT.mkdir(parents=True, exist_ok=True)

for fold, model in models.items():

    joblib.dump(
        model, OUT / f"fold_{fold}.joblib"
    )

    model.save_model(
        str(OUT / f"fold_{fold}.json")
    )

config = {
    "features": FEATURES,
    "parameters": PARAMS,
    "xgboost_version": xgb.__version__,
    "folds": manifest
}

(OUT / "manifest.json").write_text(
    json.dumps(config, indent=2)
)

print("\nALL FOLD MODELS VERIFIED AND SAVED")
