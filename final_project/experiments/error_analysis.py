from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score
)

ROOT = Path("artifacts/main")
THRESHOLD = 0.5

attr = pd.read_csv(
    ROOT / "oof_feature_attribution.csv"
)

features = pd.read_csv(
    ROOT / "features.csv"
)

df = attr.merge(
    features[
        ["id", "split", "mask", "box", "reference"]
    ],
    on="id",
    validate="one_to_one"
)

assert len(df) == 1133
assert (df.split == "dev").all()
assert df.id.is_unique

df["prediction"] = (
    df.probability >= THRESHOLD
).astype(int)

df["error_type"] = np.select(
    [
        (df.y == 0) & (df.prediction == 1),
        (df.y == 1) & (df.prediction == 0),
        (df.y == 0) & (df.prediction == 0)
    ],
    ["FP", "FN", "TN"],
    default="TP"
)

tn, fp, fn, tp = confusion_matrix(
    df.y,
    df.prediction,
    labels=[0, 1]
).ravel()

print("=== DEVELOPMENT PERFORMANCE ===")
print("Threshold:", THRESHOLD)
print("Images:", len(df))
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("AP:", average_precision_score(
    df.y, df.probability
))

print("AUROC:", roc_auc_score(
    df.y, df.probability
))

print("F1:", f1_score(
    df.y, df.prediction
))

print("Recall:", recall_score(
    df.y, df.prediction
))

print("Precision:", precision_score(
    df.y, df.prediction,
    zero_division=0
))

print("FPR:", fp / max(fp + tn, 1))

false_pos = df[
    df.error_type == "FP"
].sort_values(
    "probability",
    ascending=False
)

false_neg = df[
    df.error_type == "FN"
].sort_values("probability")

false_pos.to_csv(
    ROOT / "development_false_positives.csv",
    index=False
)

false_neg.to_csv(
    ROOT / "development_false_negatives.csv",
    index=False
)

cols = [
    "id", "category", "defect",
    "y", "probability", "fold"
]

print("\n=== FALSE POSITIVES ===")
print(
    false_pos[cols].head(10)
    .to_string(index=False)
)

print("\n=== FALSE NEGATIVES ===")
print(
    false_neg[cols].head(10)
    .to_string(index=False)
)

# Category-level performance

rows = []

for category, g in df.groupby("category"):

    tn, fp, fn, tp = confusion_matrix(
        g.y,
        g.prediction,
        labels=[0, 1]
    ).ravel()

    rows.append({
        "category": category,
        "n": len(g),
        "normal": int((g.y == 0).sum()),
        "anomaly": int((g.y == 1).sum()),
        "AP": average_precision_score(
            g.y, g.probability
        ),
        "AUROC": roc_auc_score(
            g.y, g.probability
        ),
        "F1": f1_score(
            g.y, g.prediction,
            zero_division=0
        ),
        "FP": fp,
        "FN": fn,
        "recall": tp / max(tp + fn, 1),
        "FPR": fp / max(fp + tn, 1)
    })

summary = pd.DataFrame(rows)

summary.to_csv(
    ROOT / "development_category_results.csv",
    index=False
)

print("\n=== CATEGORY RESULTS ===")
print(summary.to_string(index=False))

# Error-specific feature attribution

shap_cols = [
    c for c in df.columns
    if c.startswith("shap_")
]

error_shap = (
    df.groupby("error_type")[shap_cols]
    .mean()
    .T
)

error_shap.to_csv(
    ROOT / "error_group_shap.csv"
)

print("\nError analysis completed.")
