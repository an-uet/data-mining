import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

SEED = 42
OUT = Path("artifacts/main")
PILOT = ["bottle", "carpet", "hazelnut"]

# Load cached features
df = pd.read_csv(OUT / "features.csv")

# Development only, excluding pilot categories
dev = df[
    (df["split"] == "dev") &
    (~df["category"].isin(PILOT))
].reset_index(drop=True)

raw = [
    "visual_max",
    "semantic_score",
    "normal_similarity",
    "anomaly_similarity"
]

spatial = [
    "mean", "std", "p95", "top5",
    "area", "entropy", "components", "largest"
]

reference = [
    "nearest", "topk",
    "local_distance", "local_global_ratio"
]

semantic = [
    "margin", "prompt_variance", "roi_gap"
]

full = raw + spatial + reference + semantic + [
    "disagreement"
]

feature_sets = {
    "M1_visual": ["visual_max"],

    "M2_semantic_raw": [
        "semantic_score",
        "normal_similarity",
        "anomaly_similarity"
    ],

    "M3_visual_spatial":
        ["visual_max"] + spatial,

    "M4_visual_spatial_reference":
        ["visual_max"] + spatial + reference,

    "M5_semantic_all": [
        "semantic_score",
        "normal_similarity",
        "anomaly_similarity"
    ] + semantic,

    "M6_visual_semantic_raw": raw,

    "M7_visual_spatial_semantic":
        raw + spatial,

    "M8_without_disagreement": [
        f for f in full if f != "disagreement"
    ],

    "M9_full": full
}

def mi_score(X, y):
    return mutual_info_classif(
        X, y, random_state=SEED
    )

models = {
    "LR": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            random_state=SEED
        )
    ),
    "RF": RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        random_state=SEED,
        n_jobs=4
    ),
    "XGB": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        reg_lambda=1,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=4
    )
}

y = dev["y"].to_numpy()

strata = (
    dev["category"].astype(str) + "_" +
    dev["y"].astype(str)
)

folds = list(
    StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    ).split(dev, strata)
)

print("Development samples:", len(dev))
print("Categories:", dev.category.nunique())
print("Excluded pilot:", PILOT)

assert len(dev) > 0
assert dev.category.nunique() == 12
assert np.isfinite(
    dev[full].to_numpy(dtype=float)
).all(), "Features contain NaN or Inf"

results = []
fold_results = []

for fs_name, features in feature_sets.items():

    X = dev[features].to_numpy()

    for model_name, model in models.items():

        estimator = model

        if fs_name == "T9_topk":
            estimator = make_pipeline(
                SelectKBest(mi_score, k=8),
                model
            )

        scores = cross_validate(
            estimator,
            X,
            y,
            cv=folds,
            scoring={
                "ap": "average_precision",
                "auc": "roc_auc"
            },
            n_jobs=1,
            error_score="raise"
        )

        result = {
            "feature_set": fs_name,
            "classifier": model_name,
            "dimension": (
                8 if fs_name == "T9_topk"
                else len(features)
            ),
            "cv_ap_mean": np.mean(scores["test_ap"]),
            "cv_ap_std": np.std(scores["test_ap"], ddof=1),
            "cv_auc_mean": np.mean(scores["test_auc"]),
            "cv_auc_std": np.std(scores["test_auc"], ddof=1)
        }

        results.append(result)

        for k in range(len(folds)):
            fold_results.append({
                "feature_set": fs_name,
                "classifier": model_name,
                "fold": k,
                "ap": scores["test_ap"][k],
                "auc": scores["test_auc"][k]
            })

        print(result, flush=True)

        # Save intermediate results
        pd.DataFrame(results).sort_values(
            "cv_ap_mean", ascending=False
        ).to_csv(
            OUT / "modality_ablation_results.csv",
            index=False
        )

        pd.DataFrame(fold_results).to_csv(
            OUT / "modality_ablation_folds.csv",
            index=False
        )

results = pd.DataFrame(results).sort_values(
    "cv_ap_mean", ascending=False
)

print("\n=== FINAL DEVELOPMENT RESULTS ===")
print(results.to_string(index=False))

