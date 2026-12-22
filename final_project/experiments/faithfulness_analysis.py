from pathlib import Path
import numpy as np
import pandas as pd

from scipy.stats import spearmanr, wilcoxon

ROOT = Path("artifacts/main")
SRC = ROOT / "faithfulness_v2_development"
OUT = SRC / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 2000

paired = pd.read_csv(SRC / "paired_images.csv")
interventions = pd.read_csv(SRC / "interventions.csv")
missing = pd.read_csv(SRC / "missing_controls.csv")
recon = pd.read_csv(SRC / "reconstruction.csv")

# ==========================================
# 1. Reconstruction audit
# ==========================================

print("=== RECONSTRUCTION AUDIT ===")

assert (SRC / "COMPLETE").exists()
assert len(recon) == 120
assert recon.id.is_unique

for col in [
    "features_match",
    "reference_match",
    "box_match"
]:
    assert recon[col].astype(str).str.lower().eq("true").all()

assert recon.prob_error.max() < 1e-5

print("Images:", len(recon))
print("Max probability error:", recon.prob_error.max())
print("Max map error:", recon.map_max_error.max())
print("Max feature error:", recon.feature_max_error.max())
print("Reconstruction: PASS")

# ==========================================
# 2. Paired bootstrap
# ==========================================

def bootstrap_ci(df, column):
    rng = np.random.default_rng(SEED)

    values = df[column].to_numpy()

    groups = [
        g.index.to_numpy()
        for _, g in df.reset_index(drop=True)
                      .groupby("category")
    ]

    boot = []

    for _ in range(N_BOOT):
        idx = np.concatenate([
            rng.choice(g, len(g), replace=True)
            for g in groups
        ])

        boot.append(values[idx].mean())

    return np.quantile(boot, [.025, .975])


def safe_wilcoxon(x):
    x = np.asarray(x)

    if np.allclose(x, 0):
        return 1.0

    return wilcoxon(
        x,
        alternative="two-sided"
    ).pvalue


# ==========================================
# 3. Common-subset comparison
# ==========================================

results = []
common_tables = []

for control in ["random", "low"]:

    a = paired[
        (paired.roi == "adaptive") &
        (paired.control == control)
    ].copy()

    f = paired[
        (paired.roi == "fixed") &
        (paired.control == control)
    ].copy()

    cols = [
        "id", "category",
        "area_fraction",
        "pixel_change_mae",
        "delta_margin",
        "delta_margin_control",
        "contrast_margin",
        "contrast_probability",
        "base_probability",
        "base_positive",
        "flip"
    ]

    common = a[cols].merge(
        f[cols],
        on=["id", "category"],
        suffixes=("_adaptive", "_fixed"),
        validate="one_to_one"
    )

    common = common.reset_index(drop=True)
    common["control"] = control

    assert np.allclose(
        common.base_probability_adaptive,
        common.base_probability_fixed
    )

    common["margin_gain"] = (
        common.contrast_margin_adaptive -
        common.contrast_margin_fixed
    )

    common["probability_gain"] = (
        common.contrast_probability_adaptive -
        common.contrast_probability_fixed
    )

    common["target_margin_gain"] = (
        common.delta_margin_adaptive -
        common.delta_margin_fixed
    )

    common["area_ratio"] = (
        common.area_fraction_adaptive /
        common.area_fraction_fixed
    )

    lo, hi = bootstrap_ci(
        common, "margin_gain"
    )

    plo, phi = bootstrap_ci(
        common, "probability_gain"
    )

    rho, rho_p = spearmanr(
        common.area_fraction_adaptive,
        common.margin_gain
    )

    rho_mae, rho_mae_p = spearmanr(
        common.pixel_change_mae_adaptive -
        common.pixel_change_mae_fixed,
        common.margin_gain
    )

    row = {
        "control": control,
        "n_common": len(common),

        "fixed_contrast":
            common.contrast_margin_fixed.mean(),

        "adaptive_contrast":
            common.contrast_margin_adaptive.mean(),

        "mean_margin_gain":
            common.margin_gain.mean(),

        "margin_ci_low": lo,
        "margin_ci_high": hi,

        "mean_probability_gain":
            common.probability_gain.mean(),

        "probability_ci_low": plo,
        "probability_ci_high": phi,

        "adaptive_win_rate":
            (common.margin_gain > 0).mean(),

        "wilcoxon_p":
            safe_wilcoxon(common.margin_gain),

        "mean_fixed_area":
            common.area_fraction_fixed.mean(),

        "mean_adaptive_area":
            common.area_fraction_adaptive.mean(),

        "median_area_ratio":
            common.area_ratio.median(),

        "area_gain_spearman": rho,
        "area_gain_p": rho_p,

        "pixel_change_gain_spearman": rho_mae,
        "pixel_change_gain_p": rho_mae_p
    }

    results.append(row)
    common_tables.append(common)

summary = pd.DataFrame(results)

summary.to_csv(
    OUT / "common_subset_summary.csv",
    index=False
)

common = pd.concat(
    common_tables,
    ignore_index=True
)

common.to_csv(
    OUT / "common_subset_per_image.csv",
    index=False
)

print("\n=== COMMON SUBSET RESULTS ===")
print(summary.T.to_string())

# ==========================================
# 4. Category-level comparison
# ==========================================

category = common.groupby(
    ["control", "category"]
).agg(
    n=("id", "size"),
    fixed_contrast=("contrast_margin_fixed", "mean"),
    adaptive_contrast=("contrast_margin_adaptive", "mean"),
    margin_gain=("margin_gain", "mean"),
    adaptive_area=("area_fraction_adaptive", "mean"),
    fixed_area=("area_fraction_fixed", "mean")
).reset_index()

category.to_csv(
    OUT / "category_comparison.csv",
    index=False
)

print("\n=== CATEGORY COMPARISON ===")
print(category.to_string(index=False))

# ==========================================
# 5. Missing-control analysis
# ==========================================

targets = interventions[
    (interventions.roi == "adaptive") &
    (interventions.arm == "target")
].copy()

assert targets.id.is_unique
assert len(targets) == 120

eligible_ids = set(
    paired.loc[
        (paired.roi == "adaptive") &
        (paired.control == "random"),
        "id"
    ]
)

targets["eligible"] = targets.id.isin(
    eligible_ids
)

targets["group"] = np.where(
    targets.eligible,
    "included",
    "excluded"
)

selection = targets.groupby("group").agg(
    n=("id", "size"),
    mean_area=("area_fraction", "mean"),
    median_area=("area_fraction", "median"),
    mean_base_probability=("base_probability", "mean"),
    mean_target_margin_drop=("delta_margin", "mean"),
    mean_target_probability_drop=("delta_probability", "mean"),
    mean_pixel_change=("pixel_change_mae", "mean")
).reset_index()

selection.to_csv(
    OUT / "selection_bias_summary.csv",
    index=False
)

coverage = targets.groupby("category").agg(
    n=("id", "size"),
    included=("eligible", "sum"),
    mean_area=("area_fraction", "mean")
).reset_index()

coverage["excluded"] = (
    coverage.n - coverage.included
)

coverage["coverage"] = (
    coverage.included / coverage.n
)

coverage.to_csv(
    OUT / "control_coverage.csv",
    index=False
)

print("\n=== INCLUDED VS EXCLUDED ===")
print(selection.to_string(index=False))

print("\n=== COVERAGE BY CATEGORY ===")
print(coverage.to_string(index=False))

print("\n=== MISSING CONTROL REASONS ===")
print(
    missing.groupby(
        ["roi", "reason"]
    ).size().to_string()
)

print("\nAnalysis completed:", OUT)
