from pathlib import Path
from functools import partial

import json
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif
)

ROOT = Path("artifacts/main")
OUT = ROOT / "paired_comparison"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 2000

cfg = json.loads(
    (ROOT / "oof_models" / "manifest.json").read_text()
)

ALL = cfg["features"]
RAW = ALL[:4]
SPATIAL = ALL[4:12]

PARAMS = cfg["parameters"]

features = pd.read_csv(ROOT / "features.csv")
attr = pd.read_csv(ROOT / "oof_feature_attribution.csv")

dev = features.merge(
    attr[["id", "fold", "probability"]],
    on="id",
    validate="one_to_one"
).reset_index(drop=True)

assert len(dev) == 1133
assert (dev.split == "dev").all()
assert not dev.category.isin(
    ["bottle", "carpet", "hazelnut"]
).any()

y = dev.y.to_numpy()
base = dev.probability.to_numpy()

folds = {
    f: (
        np.where(dev.fold.to_numpy() != f)[0],
        np.where(dev.fold.to_numpy() == f)[0]
    )
    for f in range(5)
}

def lr():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            random_state=SEED
        )
    )

def rf():
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        n_jobs=4,
        random_state=SEED
    )

def xgb():
    return XGBClassifier(**PARAMS)

def top8():
    return make_pipeline(
        SelectKBest(
            partial(
                mutual_info_classif,
                random_state=SEED
            ),
            k=8
        ),
        xgb()
    )

arms = {
    "B0_majority": (None, []),
    "B1_visual": (None, ["visual_max"]),
    "B2_semantic": (None, ["semantic_score"]),
    "B3_area_LR": (lr, ["area"]),
    "B4_raw_LR": (lr, RAW),
    "B5_raw_RF": (rf, RAW),
    "B6_raw_XGB": (xgb, RAW),
    "B7_MI_top8": (top8, ALL),
    "B8_raw_spatial": (xgb, RAW + SPATIAL),
    "B9_full_LR": (lr, ALL),
    "B10_full_RF": (rf, ALL)
}

predictions = {
    "EVA_AD": base.copy()
}

fold_rows = []

for name, (factory, cols) in arms.items():

    p = np.zeros(len(dev))

    for fold, (tr, va) in folds.items():

        if name == "B0_majority":

            # Constant score across all images.
            p[va] = 1.0

        elif factory is None:

            # Direct anomaly score.
            p[va] = dev.iloc[va][cols[0]].to_numpy()

        else:

            model = factory()

            Xtr = dev.iloc[tr][cols].to_numpy(float)
            Xva = dev.iloc[va][cols].to_numpy(float)

            model.fit(Xtr, y[tr])
            p[va] = model.predict_proba(Xva)[:, 1]

        fold_rows.append({
            "method": name,
            "fold": fold,
            "AP": average_precision_score(
                y[va], p[va]
            ),
            "AUROC": roc_auc_score(
                y[va], p[va]
            )
        })

    predictions[name] = p

    print(
        name,
        "AP:", average_precision_score(y, p),
        "AUROC:", roc_auc_score(y, p),
        flush=True
    )

# Confirm stored EVA-AD predictions.

for fold, (tr, va) in folds.items():

    model = joblib.load(
        ROOT / "oof_models" / f"fold_{fold}.joblib"
    )

    p = model.predict_proba(
        dev.iloc[va][ALL].to_numpy(float)
    )[:, 1]

    assert np.max(np.abs(p - base[va])) < 1e-5

    fold_rows.append({
        "method": "EVA_AD",
        "fold": fold,
        "AP": average_precision_score(
            y[va], p
        ),
        "AUROC": roc_auc_score(
            y[va], p
        )
    })

# Save per-image predictions for paired analysis.

pred_df = dev[
    ["id", "category", "defect", "y", "fold"]
].copy()

for name, p in predictions.items():
    pred_df[name] = p

pred_df.to_csv(
    OUT / "oof_predictions.csv",
    index=False
)

fold_df = pd.DataFrame(fold_rows)

fold_df.to_csv(
    OUT / "fold_results.csv",
    index=False
)

# Main results: pooled OOF and mean fold scores.

summary = []

for name, p in predictions.items():

    g = fold_df[fold_df.method == name]

    summary.append({
        "method": name,
        "pooled_AP": average_precision_score(y, p),
        "pooled_AUROC": roc_auc_score(y, p),
        "mean_fold_AP": g.AP.mean(),
        "std_fold_AP": g.AP.std(ddof=1),
        "mean_fold_AUROC": g.AUROC.mean(),
        "std_fold_AUROC": g.AUROC.std(ddof=1)
    })

summary = pd.DataFrame(summary).sort_values(
    "pooled_AP", ascending=False
)

summary.to_csv(
    OUT / "main_results.csv",
    index=False
)

# Paired stratified bootstrap.
# Preserve category and label composition.

rng = np.random.default_rng(SEED)

groups = [
    g.index.to_numpy()
    for _, g in dev.groupby(["category", "y"])
]

boot_idx = [
    np.concatenate([
        rng.choice(g, len(g), replace=True)
        for g in groups
    ])
    for _ in range(N_BOOT)
]

base_ap = average_precision_score(y, base)
base_auc = roc_auc_score(y, base)

results = []

for name, p in predictions.items():

    if name == "EVA_AD":
        continue

    dap = []
    dauc = []

    for i in boot_idx:

        dap.append(
            average_precision_score(y[i], base[i]) -
            average_precision_score(y[i], p[i])
        )

        dauc.append(
            roc_auc_score(y[i], base[i]) -
            roc_auc_score(y[i], p[i])
        )

    row = {
        "baseline": name,
        "delta_AP": (
            base_ap - average_precision_score(y, p)
        ),
        "AP_CI_low": np.quantile(dap, .025),
        "AP_CI_high": np.quantile(dap, .975),
        "delta_AUROC": (
            base_auc - roc_auc_score(y, p)
        ),
        "AUROC_CI_low": np.quantile(dauc, .025),
        "AUROC_CI_high": np.quantile(dauc, .975)
    }

    results.append(row)

    print(
        "Paired comparison:", name,
        row,
        flush=True
    )

result = pd.DataFrame(results)

result.to_csv(
    OUT / "paired_bootstrap.csv",
    index=False
)

print("\n=== MAIN RESULTS ===")
print(summary.to_string(index=False))

print("\n=== PAIRED BOOTSTRAP ===")
print(result.to_string(index=False))
