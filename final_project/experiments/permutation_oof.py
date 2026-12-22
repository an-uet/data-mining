from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

ROOT = Path("artifacts/main")

N_REPEATS = 20
N_BOOT = 1000
SEED = 42

cfg = json.loads(
    (ROOT / "oof_models" /
     "manifest.json").read_text()
)

FEATURES = cfg["features"]

df = pd.read_csv(ROOT / "features.csv")

attr = pd.read_csv(
    ROOT / "oof_feature_attribution.csv"
)

df = df.merge(
    attr[["id", "fold", "probability"]],
    on="id",
    validate="one_to_one"
).reset_index(drop=True)

assert (df.split == "dev").all()
assert len(df) == 1133

X = df[FEATURES].to_numpy(dtype=float)
y = df.y.to_numpy()
base = df.probability.to_numpy()

rng = np.random.default_rng(SEED)

models = {
    f: joblib.load(
        ROOT / "oof_models" / f"fold_{f}.joblib"
    )
    for f in range(5)
}

folds = {
    f: np.where(df.fold.to_numpy() == f)[0]
    for f in models
}

groups = [
    g.index.to_numpy()
    for _, g in df.groupby(["category", "y"])
]

bootstrap_indices = [
    np.concatenate([
        rng.choice(g, len(g), replace=True)
        for g in groups
    ])
    for _ in range(N_BOOT)
]

base_ap = average_precision_score(y, base)
base_auc = roc_auc_score(y, base)

rows = []

for j, feature in enumerate(FEATURES):

    predictions = np.zeros(
        (N_REPEATS, len(df))
    )

    for r in range(N_REPEATS):

        for fold, va in folds.items():

            Z = X[va].copy()

            cats = df.iloc[va].category.to_numpy()

            for category in np.unique(cats):

                idx = np.where(cats == category)[0]

                Z[idx, j] = rng.permutation(
                    Z[idx, j]
                )

            predictions[r, va] = (
                models[fold].predict_proba(Z)[:, 1]
            )

    ap_drop = np.array([
        base_ap - average_precision_score(y, p)
        for p in predictions
    ])

    auc_drop = np.array([
        base_auc - roc_auc_score(y, p)
        for p in predictions
    ])

    boot_ap = []
    boot_auc = []

    for i in bootstrap_indices:

        # Resample a permutation realization
        # along with the paired evaluation images.
        r = rng.integers(N_REPEATS)
        p = predictions[r]

        boot_ap.append(
            average_precision_score(y[i], base[i]) -
            average_precision_score(y[i], p[i])
        )

        boot_auc.append(
            roc_auc_score(y[i], base[i]) -
            roc_auc_score(y[i], p[i])
        )

    row = {
        "feature": feature,
        "ap_drop": ap_drop.mean(),
        "ap_repeat_std": ap_drop.std(ddof=1),
        "ap_ci_low": np.quantile(boot_ap, .025),
        "ap_ci_high": np.quantile(boot_ap, .975),
        "auc_drop": auc_drop.mean(),
        "auc_ci_low": np.quantile(boot_auc, .025),
        "auc_ci_high": np.quantile(boot_auc, .975)
    }

    rows.append(row)

    print(row, flush=True)

result = pd.DataFrame(rows).sort_values(
    "ap_drop", ascending=False
)

result.to_csv(
    ROOT / "permutation_importance_oof.csv",
    index=False
)

print("\n=== BASELINE ===")
print("Pooled OOF AP:", base_ap)
print("Pooled OOF AUROC:", base_auc)

print("\n=== PERMUTATION IMPORTANCE ===")
print(result.to_string(index=False))
