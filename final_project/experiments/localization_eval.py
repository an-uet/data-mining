from pathlib import Path

import cv2
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

ROOT = Path("artifacts/main")

PILOT = {
    "bottle",
    "carpet",
    "hazelnut"
}

SIZE = 224
N_BINS = 4096
MAX_FPR = 0.30

df = pd.read_csv(ROOT / "features.csv")

df = df[
    (df["split"] == "dev") &
    (~df["category"].isin(PILOT))
].copy()

print("Development images:", len(df))
print("Categories:", df.category.nunique())
print("Normal:", (df.y == 0).sum())
print("Anomaly:", (df.y == 1).sum())


def load_map(sid):

    path = ROOT / "maps" / f"{sid}.npy"

    a = np.load(path)
    a = np.squeeze(a).astype(np.float32)

    if a.ndim != 2:
        raise ValueError(f"Invalid map shape: {path}")

    if not np.isfinite(a).all():
        raise ValueError(f"Invalid scores: {path}")

    return cv2.resize(
        a,
        (SIZE, SIZE),
        interpolation=cv2.INTER_LINEAR
    )


def load_mask(r):

    if int(r.y) == 0:
        return np.zeros(
            (SIZE, SIZE),
            dtype=bool
        )

    m = cv2.imread(
        str(r["mask"]),
        cv2.IMREAD_GRAYSCALE
    )

    if m is None:
        raise ValueError(
            f"Missing mask: {r.id}"
        )

    m = cv2.resize(
        m,
        (SIZE, SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    m = m > 0

    if not m.any():
        raise ValueError(
            f"Empty anomaly mask: {r.id}"
        )

    return m


def gt_box(mask):

    ys, xs = np.where(mask)

    return np.array([
        xs.min(),
        ys.min(),
        xs.max() + 1,
        ys.max() + 1
    ], dtype=float)


def box_area(b):

    return (
        max(0, b[2] - b[0]) *
        max(0, b[3] - b[1])
    )


def box_metrics(pred, gt):

    if len(pred) != 4:
        return 0.0, 0.0, 0.0

    pred = np.clip(pred, 0, SIZE)

    inter = (
        max(
            0,
            min(pred[2], gt[2]) -
            max(pred[0], gt[0])
        ) *
        max(
            0,
            min(pred[3], gt[3]) -
            max(pred[1], gt[1])
        )
    )

    pa = box_area(pred)
    ga = box_area(gt)

    union = pa + ga - inter

    return (
        inter / max(union, 1e-12),
        inter / max(ga, 1e-12),
        inter / max(pa, 1e-12)
    )


def compute_aupro(maps, masks):

    lo = min(float(a.min()) for a in maps)
    hi = max(float(a.max()) for a in maps)

    neg_hist = np.zeros(N_BINS)
    pro_hist = np.zeros(N_BINS)

    n_regions = 0

    for a, m in zip(maps, masks):

        bins = np.clip(
            (
                (a - lo) /
                max(hi - lo, 1e-12) *
                (N_BINS - 1)
            ).astype(np.int32),
            0,
            N_BINS - 1
        )

        neg_hist += np.bincount(
            bins[~m].ravel(),
            minlength=N_BINS
        )

        n, labels = cv2.connectedComponents(
            m.astype(np.uint8),
            connectivity=8
        )

        for region in range(1, n):

            values = bins[labels == region]

            if values.size == 0:
                continue

            pro_hist += (
                np.bincount(
                    values,
                    minlength=N_BINS
                ) / values.size
            )

            n_regions += 1

    if n_regions == 0 or neg_hist.sum() == 0:
        return np.nan

    fpr = np.r_[
        0.0,
        np.cumsum(neg_hist[::-1]) /
        neg_hist.sum()
    ]

    pro = np.r_[
        0.0,
        np.cumsum(pro_hist[::-1]) /
        n_regions
    ]

    j = np.searchsorted(
        fpr,
        MAX_FPR,
        side="right"
    )

    x = fpr[:j]
    y = pro[:j]

    if x[-1] < MAX_FPR and j < len(fpr):

        t = (
            (MAX_FPR - x[-1]) /
            (fpr[j] - x[-1])
        )

        y_at_limit = (
            y[-1] +
            t * (pro[j] - y[-1])
        )

        x = np.r_[x, MAX_FPR]
        y = np.r_[y, y_at_limit]

    return np.trapz(y, x) / MAX_FPR


image_rows = []
category_rows = []

for category, g in df.groupby("category"):

    print(
        f"\nEvaluating {category}: "
        f"{len(g)} images",
        flush=True
    )

    maps = []
    masks = []
    local_rows = []

    for _, r in g.iterrows():

        a = load_map(r.id)
        m = load_mask(r)

        maps.append(a)
        masks.append(m)

        if int(r.y) == 0:
            continue

        gt = gt_box(m)

        pred = json.loads(r["box"])

        pred = (
            np.asarray(pred, dtype=float)
            if pred is not None else
            np.array([])
        )

        iou, coverage, precision = box_metrics(
            pred, gt
        )

        py, px = np.unravel_index(
            np.argmax(a),
            a.shape
        )

        pointing = float(m[py, px])

        row = {
            "id": r.id,
            "category": category,
            "defect": r.defect,
            "bbox_iou": iou,
            "iou_at_05": float(iou >= 0.5),
            "gt_coverage": coverage,
            "box_precision": precision,
            "pointing_accuracy": pointing
        }

        image_rows.append(row)
        local_rows.append(row)

    pixel_scores = np.concatenate([
        a.ravel() for a in maps
    ])

    pixel_labels = np.concatenate([
        m.ravel() for m in masks
    ])

    loc = pd.DataFrame(local_rows)

    result = {
        "category": category,
        "n_images": len(g),
        "n_anomaly": int((g.y == 1).sum()),

        "pixel_auroc": roc_auc_score(
            pixel_labels,
            pixel_scores
        ),

        "pixel_ap": average_precision_score(
            pixel_labels,
            pixel_scores
        ),

        "aupro_030": compute_aupro(
            maps, masks
        ),

        "bbox_iou": loc.bbox_iou.mean(),

        "iou_at_05": loc.iou_at_05.mean(),

        "gt_coverage": loc.gt_coverage.mean(),

        "box_precision": loc.box_precision.mean(),

        "pointing_accuracy":
            loc.pointing_accuracy.mean()
    }

    category_rows.append(result)

    print(
        pd.Series(result).to_string(),
        flush=True
    )

    del maps, masks
    del pixel_scores, pixel_labels


images = pd.DataFrame(image_rows)
categories = pd.DataFrame(category_rows)

metrics = [
    "pixel_auroc",
    "pixel_ap",
    "aupro_030",
    "bbox_iou",
    "iou_at_05",
    "gt_coverage",
    "box_precision",
    "pointing_accuracy"
]

summary = pd.DataFrame({
    "metric": metrics,
    "macro_mean": [
        categories[m].mean()
        for m in metrics
    ],
    "category_std": [
        categories[m].std()
        for m in metrics
    ]
})

images.to_csv(
    ROOT / "localization_per_image.csv",
    index=False
)

categories.to_csv(
    ROOT / "localization_per_category.csv",
    index=False
)

summary.to_csv(
    ROOT / "localization_summary.csv",
    index=False
)

print("\n=== PER CATEGORY ===")
print(categories.round(4).to_string(index=False))

print("\n=== MACRO SUMMARY ===")
print(summary.round(4).to_string(index=False))

print("\nSaved localization results.")

