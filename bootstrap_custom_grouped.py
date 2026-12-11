import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(os.environ["MEFDR_PROJECT_ROOT"])

PRED_FILE = (
    ROOT
    / "analysis_results/m4_grouped_validation"
    / "custom_cycles_lmax3_m4_grouped_validation_pairs.csv"
)

OUT_DIR = ROOT / "analysis_results/m4_grouped_bootstrap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUT = (
    OUT_DIR
    / "custom_cycles_lmax3_m4_grouped_paired_bootstrap_summary.tsv"
)

RAW_OUT = (
    OUT_DIR
    / "custom_cycles_lmax3_m4_grouped_paired_bootstrap_raw.csv"
)

RANDOM_STATE = 2026
N_BOOT = 2000

COMPARISONS = [
    ("full_fusion", "drug2ways_only"),
    ("full_fusion", "topology_only"),
    ("full_plus_topology", "topology_only"),
    ("full_plus_topology", "full_fusion"),
]

SCHEMES = [
    "pair_stratified",
    "drug_grouped",
    "disease_grouped",
]


print("=" * 96)
print("M4 GROUPED PAIRED BOOTSTRAP")
print("CUSTOM / CYCLES / LMAX=3")
print("=" * 96)


df = pd.read_csv(PRED_FILE)

required_base = {
    "source",
    "target",
    "clinicaltrial_positive",
}

missing_base = sorted(required_base - set(df.columns))
if missing_base:
    raise ValueError(
        "Missing required columns: "
        + ", ".join(missing_base)
    )

y = pd.to_numeric(
    df["clinicaltrial_positive"],
    errors="raise",
).astype(int).to_numpy()

print("Pairs =", len(df))
print("Positives =", int(y.sum()))
print("Negatives =", int((1 - y).sum()))
print("Unique drugs =", df["source"].nunique())
print("Unique diseases =", df["target"].nunique())


def pred_col(scheme, model):
    return f"{scheme}__{model}"


for scheme in SCHEMES:
    for model_a, model_b in COMPARISONS:
        for model in (model_a, model_b):
            col = pred_col(scheme, model)
            if col not in df.columns:
                raise ValueError(
                    f"Missing prediction column: {col}"
                )


rng = np.random.default_rng(RANDOM_STATE)

raw_rows = []
summary_rows = []


def calculate_metrics(y_true, p_a, p_b):
    auroc_a = roc_auc_score(y_true, p_a)
    auroc_b = roc_auc_score(y_true, p_b)

    auprc_a = average_precision_score(y_true, p_a)
    auprc_b = average_precision_score(y_true, p_b)

    return {
        "delta_auroc": auroc_a - auroc_b,
        "delta_auprc": auprc_a - auprc_b,
    }


def pair_stratified_indices():
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)

    bp = rng.choice(
        pos_idx,
        size=len(pos_idx),
        replace=True,
    )
    bn = rng.choice(
        neg_idx,
        size=len(neg_idx),
        replace=True,
    )

    return np.concatenate([bp, bn])


def cluster_bootstrap_indices(group_col):
    groups = df[group_col].astype(str)
    unique_groups = groups.unique()

    sampled_groups = rng.choice(
        unique_groups,
        size=len(unique_groups),
        replace=True,
    )

    group_to_idx = {
        g: np.flatnonzero(groups.to_numpy() == g)
        for g in unique_groups
    }

    idx_parts = [
        group_to_idx[g]
        for g in sampled_groups
    ]

    return np.concatenate(idx_parts)


print("\n" + "=" * 96)
print("RUNNING BOOTSTRAPS")
print("=" * 96)

for scheme in SCHEMES:

    if scheme == "pair_stratified":
        resampling_unit = "pair_stratified"
        cluster_col = None
    elif scheme == "drug_grouped":
        resampling_unit = "drug_cluster"
        cluster_col = "source"
    else:
        resampling_unit = "disease_cluster"
        cluster_col = "target"

    print(
        f"\nScheme: {scheme} "
        f"(bootstrap unit: {resampling_unit})"
    )

    for model_a, model_b in COMPARISONS:

        p_a_full = pd.to_numeric(
            df[pred_col(scheme, model_a)],
            errors="raise",
        ).to_numpy()

        p_b_full = pd.to_numeric(
            df[pred_col(scheme, model_b)],
            errors="raise",
        ).to_numpy()

        point = calculate_metrics(
            y,
            p_a_full,
            p_b_full,
        )

        boot_auroc = []
        boot_auprc = []

        attempts = 0

        while len(boot_auroc) < N_BOOT:

            attempts += 1

            if scheme == "pair_stratified":
                idx = pair_stratified_indices()
            else:
                idx = cluster_bootstrap_indices(
                    cluster_col
                )

            yb = y[idx]

            # Cluster bootstrap can very rarely produce a one-class sample.
            if len(np.unique(yb)) < 2:
                continue

            metrics = calculate_metrics(
                yb,
                p_a_full[idx],
                p_b_full[idx],
            )

            boot_auroc.append(
                metrics["delta_auroc"]
            )
            boot_auprc.append(
                metrics["delta_auprc"]
            )

            replicate = len(boot_auroc)

            raw_rows.append(
                {
                    "validation_scheme": scheme,
                    "bootstrap_unit": resampling_unit,
                    "comparison":
                        f"{model_a}_vs_{model_b}",
                    "model_a": model_a,
                    "model_b": model_b,
                    "replicate": replicate,
                    "n_pairs_bootstrap": len(idx),
                    "n_positive_bootstrap":
                        int(yb.sum()),
                    "delta_auroc":
                        metrics["delta_auroc"],
                    "delta_auprc":
                        metrics["delta_auprc"],
                }
            )

            if replicate % 500 == 0:
                print(
                    f"  {model_a} vs {model_b}: "
                    f"{replicate}/{N_BOOT}"
                )

        boot_auroc = np.asarray(
            boot_auroc,
            dtype=float,
        )

        boot_auprc = np.asarray(
            boot_auprc,
            dtype=float,
        )

        for metric_name, point_delta, values in [
            (
                "delta_auroc",
                point["delta_auroc"],
                boot_auroc,
            ),
            (
                "delta_auprc",
                point["delta_auprc"],
                boot_auprc,
            ),
        ]:

            summary_rows.append(
                {
                    "validation_scheme": scheme,
                    "bootstrap_unit":
                        resampling_unit,
                    "comparison":
                        f"{model_a}_vs_{model_b}",
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric_name,
                    "point_delta":
                        point_delta,
                    "bootstrap_mean_delta":
                        float(values.mean()),
                    "bootstrap_median_delta":
                        float(np.median(values)),
                    "ci95_lower":
                        float(
                            np.quantile(
                                values,
                                0.025,
                            )
                        ),
                    "ci95_upper":
                        float(
                            np.quantile(
                                values,
                                0.975,
                            )
                        ),
                    "probability_delta_gt_0":
                        float(
                            (values > 0).mean()
                        ),
                    "n_bootstrap":
                        len(values),
                    "bootstrap_attempts":
                        attempts,
                }
            )


summary = pd.DataFrame(summary_rows)
raw = pd.DataFrame(raw_rows)

summary.to_csv(
    SUMMARY_OUT,
    sep="\t",
    index=False,
)

raw.to_csv(
    RAW_OUT,
    index=False,
)


print("\n" + "=" * 96)
print("PAIRED BOOTSTRAP SUMMARY")
print("=" * 96)

display_cols = [
    "validation_scheme",
    "comparison",
    "metric",
    "point_delta",
    "ci95_lower",
    "ci95_upper",
    "probability_delta_gt_0",
]

print(
    summary[display_cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


print("\n" + "=" * 96)
print("DECISION-FOCUSED VIEW")
print("=" * 96)

focus = summary[
    summary["comparison"].isin(
        [
            "full_fusion_vs_topology_only",
            "full_plus_topology_vs_full_fusion",
        ]
    )
].copy()

print(
    focus[display_cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


print("\nSaved:")
print(SUMMARY_OUT)
print(RAW_OUT)

print("\nDONE.")
