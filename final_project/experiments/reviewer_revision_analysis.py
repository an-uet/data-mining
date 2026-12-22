import argparse
import json
from pathlib import Path
from functools import partial
from itertools import product

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

import final_holdout_evaluation as e


def metrics(y, p):
    return {
        "AP": float(average_precision_score(y, p)),
        "AUROC": float(roc_auc_score(y, p))
    }


def summarize(y, p, folds):
    result = metrics(y, p)

    scores = [
        metrics(y[folds == k], p[folds == k])
        for k in sorted(np.unique(folds))
    ]

    for key in ["AP", "AUROC"]:
        vals = [s[key] for s in scores]
        result["cv_" + key + "_mean"] = np.mean(vals)
        result["cv_" + key + "_sd"] = np.std(vals, ddof=1)

    return result


def paired(y, full, baseline, strata, n_boot, seed):
    rng = np.random.default_rng(seed)

    groups = [
        np.flatnonzero(strata == s)
        for s in np.unique(strata)
    ]

    a = metrics(y, full)
    b = metrics(y, baseline)

    draws = np.zeros((n_boot, 2))

    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(g, len(g), replace=True)
            for g in groups
        ])

        x = metrics(y[idx], full[idx])
        z = metrics(y[idx], baseline[idx])

        draws[i] = [
            x["AP"] - z["AP"],
            x["AUROC"] - z["AUROC"]
        ]

    result = {}

    for j, key in enumerate(["AP", "AUROC"]):
        result[key + "_gain"] = a[key] - b[key]
        result[key + "_ci_low"] = np.quantile(draws[:, j], .025)
        result[key + "_ci_high"] = np.quantile(draws[:, j], .975)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/main")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    root = Path(args.out)
    out = root / "reviewer_revision"
    out.mkdir(parents=True, exist_ok=True)

    locked = root / "final_holdout"
    lock = e.readj(locked / "LOCK.json")

    assert (locked / "COMPLETE").exists()
    assert e.sha(Path(e.__file__)) == lock["code_sha256"]

    for p, h in lock["inputs"].items():
        assert e.sha(root / p) == h, p

    for p, h in lock["models"].items():
        assert e.sha(locked / p) == h, p

    _, d, cached, det, cols, params = e.load_dev(root)

    y = d.y.to_numpy()
    X = d[cols].to_numpy(float)
    folds = cached.fold.to_numpy()

    strata = (
        d.category.astype(str) + "_" + d.y.astype(str)
    ).to_numpy()

    full = cached["EVA_AD"].to_numpy(float)

    assert len(d) == 1133
    assert sum(y == 1) == 829
    assert sum(y == 0) == 304
    assert set(folds) == set(range(5))

    params = dict(params, n_jobs=args.jobs)

    def xgb():
        return XGBClassifier(**params)

    config = {
        "scope": "development only",
        "n": len(d),
        "outer_folds": 5,
        "inner_folds": 3,
        "bootstrap": args.bootstrap,
        "seed": 2027,
        "posthoc_supplementary_analysis": True,
        "holdout_evaluated_again": False,
        "locked_model_changed": False
    }

    (out / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    print("PROTOCOL CHECK PASS", flush=True)

    # =========================================
    # E28: MI TOP-K SENSITIVITY
    # =========================================

    print("\nE28: MI TOP-K SENSITIVITY", flush=True)

    sweep = []
    selected = []
    mi_predictions = d[["id", "category", "y"]].copy()

    for k in range(2, 21, 2):
        pred = np.zeros(len(d))

        for fold in range(5):
            tr = folds != fold
            va = ~tr

            model = make_pipeline(
                SelectKBest(
                    partial(
                        mutual_info_classif,
                        random_state=42
                    ),
                    k=k
                ),
                xgb()
            )

            model.fit(X[tr], y[tr])
            pred[va] = model.predict_proba(X[va])[:, 1]

            selector = model.named_steps["selectkbest"]

            for name, keep in zip(
                cols, selector.get_support()
            ):
                selected.append({
                    "k": k,
                    "fold": fold,
                    "feature": name,
                    "selected": int(keep)
                })

        row = {"k": k, **summarize(y, pred, folds)}
        sweep.append(row)
        mi_predictions["k_" + str(k)] = pred

        if k == 8:
            err = np.max(
                np.abs(pred - cached["B7_MI_top8"])
            )
            assert err < 1e-5, ("k8 mismatch", err)

        if k == 20:
            err = np.max(np.abs(pred - full))
            assert err < 1e-5, ("k20 mismatch", err)

        print(row, flush=True)

        pd.DataFrame(sweep).to_csv(
            out / "mi_sweep.csv", index=False
        )

    selected = pd.DataFrame(selected)

    selected.to_csv(
        out / "mi_selected_features.csv", index=False
    )

    selected.groupby(
        ["k", "feature"]
    )["selected"].mean().reset_index().to_csv(
        out / "mi_selection_stability.csv", index=False
    )

    mi_predictions.to_csv(
        out / "mi_predictions.csv", index=False
    )

    # =========================================
    # E29: PAIRED GROUP ABLATION
    # =========================================

    print("\nE29: GROUP ABLATION", flush=True)

    groups = {
        "without_spatial": e.SPATIAL,
        "without_reference": [
            "nearest", "topk",
            "local_distance", "local_global_ratio"
        ],
        "without_semantic": [
            "margin", "prompt_variance", "roi_gap"
        ],
        "without_disagreement": ["disagreement"],
        "without_area": ["area"]
    }

    ablation = [
        {"arm": "full20", **summarize(y, full, folds)}
    ]

    comparisons = []
    group_predictions = d[["id", "category", "y"]].copy()
    group_predictions["full20"] = full

    for arm, removed in groups.items():
        use = [c for c in cols if c not in removed]
        xx = d[use].to_numpy(float)

        pred = np.zeros(len(d))

        for fold in range(5):
            tr = folds != fold
            va = ~tr

            model = xgb()
            model.fit(xx[tr], y[tr])
            pred[va] = model.predict_proba(xx[va])[:, 1]

        row = {
            "arm": arm,
            "n_features": len(use),
            **summarize(y, pred, folds)
        }

        ablation.append(row)
        group_predictions[arm] = pred

        comp = {
            "baseline": arm,
            **paired(
                y, full, pred, strata,
                args.bootstrap, 2027
            )
        }

        comparisons.append(comp)

        print(row, flush=True)
        print(comp, flush=True)

        pd.DataFrame(ablation).to_csv(
            out / "group_ablation.csv", index=False
        )

        pd.DataFrame(comparisons).to_csv(
            out / "group_paired.csv", index=False
        )

    group_predictions.to_csv(
        out / "group_predictions.csv", index=False
    )

    # =========================================
    # E30: NESTED CROSS-VALIDATION
    # =========================================

    print("\nE30: NESTED CV", flush=True)

    nested_rows = []
    nested_summary = []
    nested_paired = []

    nested_predictions = d[
        ["id", "category", "y"]
    ].copy()

    for arm in e.ARMS[3:]:

        use = e.columns(arm, cols)
        xx = d[use].to_numpy(float)

        pred = np.zeros(len(d))

        for fold in range(5):

            tr = folds != fold
            va = ~tr

            inner = list(
                StratifiedKFold(
                    n_splits=3,
                    shuffle=True,
                    random_state=42
                ).split(xx[tr], strata[tr])
            )

            if arm.endswith("_LR"):
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=2000)
                )

                grid = {
                    "logisticregression__C":
                        [.01, .1, 1, 10, 100]
                }

            elif arm.endswith("_RF"):
                model = RandomForestClassifier(
                    random_state=42,
                    n_jobs=args.jobs
                )

                grid = {
                    "n_estimators": [100, 200],
                    "max_depth": [4, 8, None],
                    "min_samples_leaf": [1, 3]
                }

            elif arm == "B7_MI_top8":
                model = make_pipeline(
                    SelectKBest(
                        partial(
                            mutual_info_classif,
                            random_state=42
                        ),
                        k=8
                    ),
                    xgb()
                )

                grid = {
                    "xgbclassifier__n_estimators": [100, 200],
                    "xgbclassifier__max_depth": [2, 3, 5],
                    "xgbclassifier__learning_rate": [.05, .1],
                    "xgbclassifier__reg_lambda": [1, 5]
                }

            else:
                model = xgb()

                grid = {
                    "n_estimators": [100, 200],
                    "max_depth": [2, 3, 5],
                    "learning_rate": [.05, .1],
                    "reg_lambda": [1, 5]
                }

            search = GridSearchCV(
                estimator=model,
                param_grid=grid,
                scoring="average_precision",
                cv=inner,
                n_jobs=1,
                refit=True,
                error_score="raise"
            )

            search.fit(xx[tr], y[tr])

            p = search.predict_proba(xx[va])[:, 1]
            pred[va] = p

            row = {
                "arm": arm,
                "fold": fold,
                "inner_best_AP": search.best_score_,
                "best_params": json.dumps(
                    search.best_params_,
                    sort_keys=True
                ),
                **metrics(y[va], p)
            }

            nested_rows.append(row)

            print("NESTED", row, flush=True)

            pd.DataFrame(nested_rows).to_csv(
                out / "nested_folds.csv", index=False
            )

            pd.DataFrame(search.cv_results_).to_csv(
                out / (
                    "search_" + arm
                    + "_fold_" + str(fold) + ".csv"
                ),
                index=False
            )

        nested_predictions[arm] = pred

        row = {
            "arm": arm,
            **summarize(y, pred, folds)
        }

        nested_summary.append(row)

        fixed = cached[arm].to_numpy(float)

        comp = {
            "arm": arm,
            "comparison": "nested_minus_fixed",
            **paired(
                y, pred, fixed, strata,
                args.bootstrap, 2027
            )
        }

        nested_paired.append(comp)

        print("NESTED SUMMARY", row, flush=True)

        pd.DataFrame(nested_summary).to_csv(
            out / "nested_summary.csv", index=False
        )

        pd.DataFrame(nested_paired).to_csv(
            out / "nested_vs_fixed.csv", index=False
        )

        nested_predictions.to_csv(
            out / "nested_predictions.csv", index=False
        )

    # Confirm locked artifacts remain unchanged.

    for p, h in lock["inputs"].items():
        assert e.sha(root / p) == h, p

    for p, h in lock["models"].items():
        assert e.sha(locked / p) == h, p

    (out / "COMPLETE").write_text(
        "All supplementary development analyses complete.\n"
        "Locked holdout models and inputs unchanged.\n"
        "No holdout predictions recomputed.\n"
    )

    print("\nALL EXPERIMENTS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
