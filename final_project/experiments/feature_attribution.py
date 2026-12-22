from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

SEED = 42
OUT = Path("artifacts/main")

df = pd.read_csv(OUT / "features.csv")

dev = df[
    (df["split"] == "dev") &
    (~df["category"].isin([
        "bottle", "carpet", "hazelnut"
    ]))
].reset_index(drop=True)

features = [
    "visual_max",
    "semantic_score",
    "normal_similarity",
    "anomaly_similarity",
    "mean", "std", "p95", "top5",
    "area", "entropy", "components", "largest",
    "nearest", "topk", "local_distance",
    "local_global_ratio",
    "margin", "prompt_variance", "roi_gap",
    "disagreement"
]

X = dev[features].to_numpy(dtype=float)
y = dev["y"].to_numpy()

strata = (
    dev["category"].astype(str)
    + "_" + dev["y"].astype(str)
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

assert np.isfinite(X).all()

oof_prob = np.zeros(len(dev))
oof_shap = np.zeros((len(dev), len(features)))
oof_bias = np.zeros(len(dev))
oof_fold = np.zeros(len(dev), dtype=int)

for fold, (tr, va) in enumerate(cv.split(X, strata)):

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        reg_lambda=1,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=4
    )

    model.fit(X[tr], y[tr])

    oof_prob[va] = model.predict_proba(X[va])[:, 1]

    dval = xgb.DMatrix(X[va])

    contrib = model.get_booster().predict(
        dval,
        pred_contribs=True
    )

    oof_shap[va] = contrib[:, :-1]
    oof_bias[va] = contrib[:, -1]
    oof_fold[va] = fold

    print(
        "Fold:", fold,
        "AP:", average_precision_score(
            y[va], oof_prob[va]
        ),
        flush=True
    )

# Verify TreeSHAP additivity
margin = oof_shap.sum(axis=1) + oof_bias

reconstructed = 1 / (
    1 + np.exp(-np.clip(margin, -50, 50))
)

error = np.max(
    np.abs(reconstructed - oof_prob)
)

print("SHAP additivity error:", error)

assert error < 1e-4

# Per-image attribution
result = dev[
    ["id", "path", "category", "defect", "y"]
].copy()

result["fold"] = oof_fold
result["probability"] = oof_prob
result["base_value"] = oof_bias

for j, feature in enumerate(features):
    result["shap_" + feature] = oof_shap[:, j]

result.to_csv(
    OUT / "oof_feature_attribution.csv",
    index=False
)

# Global importance
importance = np.abs(oof_shap).mean(axis=0)

# Stratified image bootstrap
rng = np.random.RandomState(SEED)

groups = [
    g.index.to_numpy()
    for _, g in dev.groupby(["category", "y"])
]

boot = []

for _ in range(1000):

    idx = np.concatenate([
        rng.choice(g, len(g), replace=True)
        for g in groups
    ])

    boot.append(
        np.abs(oof_shap[idx]).mean(axis=0)
    )

boot = np.asarray(boot)

summary = pd.DataFrame({
    "feature": features,
    "mean_abs_shap": importance,
    "ci_low": np.percentile(boot, 2.5, axis=0),
    "ci_high": np.percentile(boot, 97.5, axis=0)
})

summary = summary.sort_values(
    "mean_abs_shap",
    ascending=False
)

summary.to_csv(
    OUT / "shap_importance.csv",
    index=False
)

print("\n=== GLOBAL SHAP IMPORTANCE ===")
print(summary.to_string(index=False))

print(
    "\nPooled OOF AP:",
    average_precision_score(y, oof_prob)
)
