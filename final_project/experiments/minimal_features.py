
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

SEED = 42

OUT = Path("artifacts/pilot")

df = pd.read_csv(OUT / "features.csv")

# Development-only evaluation
dev = df[df["split"] == "dev"].reset_index(drop=True)

y = dev["y"].to_numpy()

strata = (
    dev["category"].astype(str)
    + "_"
    + dev["y"].astype(str)
)

folds = list(
    StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    ).split(dev, strata)
)

raw = [
    "visual_max",
    "semantic_score",
    "normal_similarity",
    "anomaly_similarity"
]

full = raw + [
    "mean", "std", "p95", "top5",
    "area", "entropy", "components", "largest",
    "nearest", "topk", "local_distance",
    "local_global_ratio",
    "margin", "prompt_variance", "roi_gap",
    "disagreement"
]

feature_sets = {
    "S1_visual": ["visual_max"],
    "S2_area": ["area"],
    "S3_semantic": ["semantic_score"],
    "S4_visual_area": ["visual_max", "area"],
    "S5_visual_semantic": [
        "visual_max", "semantic_score"
    ],
    "S6_area_semantic": [
        "area", "semantic_score"
    ],
    "S7_three_features": [
        "visual_max", "area", "semantic_score"
    ],
    "S8_four_features": [
        "visual_max", "area",
        "semantic_score", "disagreement"
    ],
    "S9_raw": raw,
    "S10_full": full
}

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
        n_jobs=2
    ),
    "XGB": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        reg_lambda=1,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=2
    )
}

results = []

for name, features in feature_sets.items():

    X = dev[features].to_numpy()

    for model_name, model in models.items():

        scores = cross_validate(
            model,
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
            "feature_set": name,
            "classifier": model_name,
            "dimension": len(features),
            "cv_ap_mean": np.mean(scores["test_ap"]),
            "cv_ap_std": np.std(scores["test_ap"]),
            "cv_auc_mean": np.mean(scores["test_auc"]),
            "cv_auc_std": np.std(scores["test_auc"])
        }

        results.append(result)

        print(result, flush=True)

results = pd.DataFrame(results)

results = results.sort_values(
    "cv_ap_mean",
    ascending=False
)

results.to_csv(
    OUT / "minimal_feature_results.csv",
    index=False
)

print("\n=== FINAL DEVELOPMENT RESULTS ===")

print(results.to_string(index=False))

