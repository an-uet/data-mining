from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif

ROOT = Path("artifacts/main")
OUT = ROOT / "eda_final"
OUT.mkdir(parents=True, exist_ok=True)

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

df = pd.read_csv(ROOT / "features.csv")

df = df[
    (df.split == "dev") &
    (~df.category.isin(
        ["bottle", "carpet", "hazelnut"]
    ))
].reset_index(drop=True)

X = df[FEATURES]
y = df.y.to_numpy()

assert np.isfinite(X.to_numpy()).all()

# 1. Class distribution

counts = pd.crosstab(df.category, df.y)
counts = counts.rename(
    columns={0: "Normal", 1: "Anomaly"}
)

counts.to_csv(OUT / "class_distribution.csv")

ax = counts.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 4)
)

ax.set_ylabel("Number of images")
ax.set_xlabel("Category")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(OUT / "class_distribution.pdf")
plt.close()

# 2. Feature correlations

corr = X.corr(method="spearman")
corr.to_csv(OUT / "spearman.csv")

fig, ax = plt.subplots(figsize=(10, 9))

im = ax.imshow(
    corr.to_numpy(),
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(FEATURES)))
ax.set_yticks(range(len(FEATURES)))

ax.set_xticklabels(
    FEATURES, rotation=90, fontsize=8
)

ax.set_yticklabels(
    FEATURES, fontsize=8
)

fig.colorbar(im, ax=ax, shrink=.8)
plt.tight_layout()
plt.savefig(OUT / "spearman.pdf")
plt.close()

# 3. Univariate feature analysis

mi = mutual_info_classif(
    X, y, random_state=42
)

rows = []

for j, f in enumerate(FEATURES):

    auc = roc_auc_score(y, X[f])

    rows.append({
        "feature": f,
        "signed_auroc": auc,
        "separability": max(auc, 1-auc),
        "direction": (
            "positive" if auc >= .5
            else "negative"
        ),
        "mutual_information": mi[j],
        "normal_median": X.loc[y == 0, f].median(),
        "anomaly_median": X.loc[y == 1, f].median()
    })

rank = pd.DataFrame(rows).sort_values(
    "separability", ascending=False
)

rank.to_csv(
    OUT / "univariate_features.csv",
    index=False
)

# 4. All feature distributions

fig, axes = plt.subplots(
    4, 5, figsize=(15, 10)
)

for ax, f in zip(axes.flat, FEATURES):

    ax.boxplot(
        [
            X.loc[y == 0, f],
            X.loc[y == 1, f]
        ],
        labels=["Normal", "Anomaly"],
        showfliers=False
    )

    ax.set_title(f, fontsize=9)
    ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig(OUT / "feature_distributions.pdf")
plt.close()

# 5. PCA visualization

Z = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
P = pca.fit_transform(Z)

fig, ax = plt.subplots(figsize=(6, 5))

for label, name in [
    (0, "Normal"), (1, "Anomaly")
]:

    ax.scatter(
        P[y == label, 0],
        P[y == label, 1],
        s=9,
        alpha=.5,
        label=name
    )

ax.set_xlabel(
    f"PC1 ({pca.explained_variance_ratio_[0]:.1%})"
)

ax.set_ylabel(
    f"PC2 ({pca.explained_variance_ratio_[1]:.1%})"
)

ax.legend()
plt.tight_layout()
plt.savefig(OUT / "pca.pdf")
plt.close()

print("Images:", len(df))
print("Categories:", df.category.nunique())

print("\n=== CLASS DISTRIBUTION ===")
print(counts)

print("\n=== FEATURE RANKING ===")
print(rank.to_string(index=False))

print("\nPCA explained variance:")
print(pca.explained_variance_ratio_)

print("\nSaved:", OUT)
