import os
from pathlib import Path

import numpy as np
import pandas as pd

from drug2ways.graph_reader import load_graph
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ================================================================
# Paths / constants
# ================================================================

ROOT = Path(os.environ["MEFDR_PROJECT_ROOT"])

INPUT_FILE = (
    ROOT
    / "analysis_results/m4_openbiolink_replication"
    / "openbiolink_cycles_lmax3_m4_feature_pairs.csv"
)

NETWORK_CANDIDATES = [
    ROOT / "results/networks/data/openbiolink_network_paper2020.tsv",
    ROOT / "results/networks/data/openbiolink_network.tsv",
]

OUT_DIR = (
    ROOT
    / "analysis_results/m4_openbiolink_fusion"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

OOF_OUT = (
    OUT_DIR
    / "openbiolink_cycles_lmax3_m4_oof_predictions.csv"
)

SUMMARY_OUT = (
    OUT_DIR
    / "openbiolink_cycles_lmax3_m4_cv_summary.tsv"
)

BOOTSTRAP_OUT = (
    OUT_DIR
    / "openbiolink_cycles_lmax3_m4_paired_bootstrap.tsv"
)

COEF_OUT = (
    OUT_DIR
    / "openbiolink_cycles_lmax3_m4_full_model_coefficients.tsv"
)

RANDOM_STATE = 2026
N_SPLITS = 5
N_BOOT = 2000


# ================================================================
# Helpers
# ================================================================

def choose_network():
    for f in NETWORK_CANDIDATES:
        if f.exists():
            return f
    raise FileNotFoundError(
        "No OpenBioLink network file found. Checked:\n"
        + "\n".join(str(x) for x in NETWORK_CANDIDATES)
    )


def make_model():
    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "logit",
                LogisticRegression(
                    solver="liblinear",
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def metric_triplet(y_true, pred):
    return {
        "auroc": float(roc_auc_score(y_true, pred)),
        "auprc": float(average_precision_score(y_true, pred)),
        "brier": float(brier_score_loss(y_true, pred)),
    }


def fit_oof(df, features, y, folds):
    pred = np.full(len(df), np.nan, dtype=float)
    fold_rows = []

    X = df[features].astype(float).to_numpy()

    for fold_id, (train_idx, test_idx) in enumerate(
        folds.split(X, y),
        start=1,
    ):
        model = make_model()
        model.fit(
            X[train_idx],
            y[train_idx],
        )

        fold_pred = model.predict_proba(
            X[test_idx]
        )[:, 1]

        pred[test_idx] = fold_pred

        m = metric_triplet(
            y[test_idx],
            fold_pred,
        )

        fold_rows.append(
            {
                "fold": fold_id,
                "auroc": m["auroc"],
                "auprc": m["auprc"],
                "brier": m["brier"],
                "n_test": int(len(test_idx)),
                "n_positive_test":
                    int(y[test_idx].sum()),
            }
        )

    if np.isnan(pred).any():
        raise RuntimeError(
            "OOF prediction contains NaN values."
        )

    return pred, pd.DataFrame(fold_rows)


def paired_stratified_bootstrap(
    y,
    pred_a,
    pred_b,
    n_boot,
    seed,
):
    rng = np.random.default_rng(seed)

    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)

    rows = []

    for b in range(n_boot):
        sampled_pos = rng.choice(
            pos_idx,
            size=len(pos_idx),
            replace=True,
        )
        sampled_neg = rng.choice(
            neg_idx,
            size=len(neg_idx),
            replace=True,
        )

        idx = np.concatenate(
            [sampled_pos, sampled_neg]
        )

        yb = y[idx]
        a = pred_a[idx]
        bb = pred_b[idx]

        ma = metric_triplet(yb, a)
        mb = metric_triplet(yb, bb)

        rows.append(
            {
                "bootstrap": b + 1,
                "delta_auroc":
                    ma["auroc"] - mb["auroc"],
                "delta_auprc":
                    ma["auprc"] - mb["auprc"],
                "delta_brier":
                    ma["brier"] - mb["brier"],
            }
        )

    return pd.DataFrame(rows)


def summarize_bootstrap(raw, comparison):
    out = []

    for metric in [
        "delta_auroc",
        "delta_auprc",
        "delta_brier",
    ]:
        x = raw[metric].to_numpy()

        if metric == "delta_brier":
            probability_better = float(
                np.mean(x < 0)
            )
        else:
            probability_better = float(
                np.mean(x > 0)
            )

        out.append(
            {
                "comparison": comparison,
                "metric": metric,
                "mean_delta": float(np.mean(x)),
                "median_delta": float(np.median(x)),
                "ci95_lower":
                    float(np.quantile(x, 0.025)),
                "ci95_upper":
                    float(np.quantile(x, 0.975)),
                "probability_better":
                    probability_better,
            }
        )

    return pd.DataFrame(out)


# ================================================================
# Load data
# ================================================================

print("=" * 96)
print("OPENBIOLINK M4 MECHANISM FUSION + TOPOLOGY CONTROL")
print("CYCLES / LMAX=3")
print("=" * 96)

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print("Input file =", INPUT_FILE)
print("Pairs =", len(df))
print(
    "Duplicate source-target pairs =",
    int(
        df.duplicated(
            ["source", "target"]
        ).sum()
    ),
)

required = {
    "source",
    "target",
    "clinicaltrial_positive",
    "drug2ways_direction_score",
    "number_of_paths",
    "n_terminal_genes",
    "n_evidence_supported_terminal_genes",
    "supported_path_fraction",
    "terminal_gene_support_fraction",
    "causal_path_fraction",
    "exact_path_fraction",
    "exact_causal_path_fraction",
    "closure_causal_path_fraction",
    "exact_correlated_path_fraction",
    "closure_correlated_path_fraction",
    "evidence_class_diversity",
}

missing = sorted(
    required - set(df.columns)
)

if missing:
    raise ValueError(
        "Input file missing required columns: "
        + ", ".join(missing)
    )

df["clinicaltrial_positive"] = pd.to_numeric(
    df["clinicaltrial_positive"],
    errors="raise",
).astype(int)

y = df[
    "clinicaltrial_positive"
].to_numpy()

n_pos = int(y.sum())
n_neg = int(len(y) - n_pos)

print("ClinicalTrials positives =", n_pos)
print("ClinicalTrials negatives =", n_neg)
print(
    "Positive fraction =",
    round(float(y.mean()), 6),
)


# ================================================================
# Rebuild complexity/evidence features if needed
# ================================================================

for col in [
    "drug2ways_direction_score",
    "number_of_paths",
    "n_terminal_genes",
    "n_evidence_supported_terminal_genes",
    "supported_path_fraction",
    "terminal_gene_support_fraction",
    "causal_path_fraction",
    "exact_path_fraction",
    "exact_causal_path_fraction",
    "closure_causal_path_fraction",
    "exact_correlated_path_fraction",
    "closure_correlated_path_fraction",
    "evidence_class_diversity",
]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )

df["log1p_number_of_paths"] = np.log1p(
    df["number_of_paths"]
)

df["log1p_terminal_genes"] = np.log1p(
    df["n_terminal_genes"]
)

df["log1p_supported_terminal_genes"] = np.log1p(
    df[
        "n_evidence_supported_terminal_genes"
    ]
)

df["any_external_evidence"] = (
    df["supported_path_fraction"] > 0
).astype(int)


# ================================================================
# Topology controls
# ================================================================

network_file = choose_network()

print("\n" + "=" * 96)
print("BUILDING TOPOLOGY CONTROLS")
print("=" * 96)
print("Network file =", network_file)

graph = load_graph(
    str(network_file),
    "tsv",
)

print("Graph nodes =", graph.number_of_nodes())
print("Graph edges =", graph.number_of_edges())

source_out_degree = []
target_in_degree = []

for source, target in zip(
    df["source"].astype(str),
    df["target"].astype(str),
):
    if source in graph:
        source_out_degree.append(
            graph.out_degree(source)
        )
    else:
        source_out_degree.append(0)

    if target in graph:
        target_in_degree.append(
            graph.in_degree(target)
        )
    else:
        target_in_degree.append(0)

df["source_out_degree"] = (
    np.asarray(
        source_out_degree,
        dtype=float,
    )
)

df["target_in_degree"] = (
    np.asarray(
        target_in_degree,
        dtype=float,
    )
)

df["log1p_source_out_degree"] = np.log1p(
    df["source_out_degree"]
)

df["log1p_target_in_degree"] = np.log1p(
    df["target_in_degree"]
)

print(
    "Source degree zero count =",
    int(
        (
            df["source_out_degree"] == 0
        ).sum()
    ),
)

print(
    "Target degree zero count =",
    int(
        (
            df["target_in_degree"] == 0
        ).sum()
    ),
)

print(
    "Mean source out-degree =",
    round(
        float(
            df["source_out_degree"].mean()
        ),
        4,
    ),
)

print(
    "Mean target in-degree =",
    round(
        float(
            df["target_in_degree"].mean()
        ),
        4,
    ),
)


# ================================================================
# Feature groups
# ================================================================

DRUG2WAYS = [
    "drug2ways_direction_score",
]

TOPOLOGY = [
    "log1p_source_out_degree",
    "log1p_target_in_degree",
]

COMPLEXITY = [
    "log1p_number_of_paths",
    "log1p_terminal_genes",
    "log1p_supported_terminal_genes",
]

EVIDENCE = [
    "supported_path_fraction",
    "terminal_gene_support_fraction",
    "any_external_evidence",
    "causal_path_fraction",
    "exact_path_fraction",
    "exact_causal_path_fraction",
    "closure_causal_path_fraction",
    "exact_correlated_path_fraction",
    "closure_correlated_path_fraction",
    "evidence_class_diversity",
]

MODEL_FEATURES = {
    "drug2ways_only":
        DRUG2WAYS,

    "topology_only":
        TOPOLOGY,

    "complexity_only":
        COMPLEXITY,

    "drug2ways_plus_complexity":
        DRUG2WAYS
        + COMPLEXITY,

    "drug2ways_plus_evidence":
        DRUG2WAYS
        + EVIDENCE,

    "full_fusion":
        DRUG2WAYS
        + COMPLEXITY
        + EVIDENCE,

    "full_plus_topology":
        DRUG2WAYS
        + COMPLEXITY
        + EVIDENCE
        + TOPOLOGY,
}

print("\n" + "=" * 96)
print("FEATURE GROUPS")
print("=" * 96)

for model_name, features in MODEL_FEATURES.items():
    print(
        model_name,
        "| n_features =",
        len(features),
    )

all_features = sorted(
    set(
        f
        for feature_list in MODEL_FEATURES.values()
        for f in feature_list
    )
)

bad_cols = [
    c
    for c in all_features
    if df[c].isna().any()
]

if bad_cols:
    raise ValueError(
        "NaN found in model features: "
        + ", ".join(bad_cols)
    )


# ================================================================
# Pair-stratified 5-fold CV
# ================================================================

print("\n" + "=" * 96)
print("RUNNING STRATIFIED 5-FOLD CV")
print("=" * 96)

folds = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

oof_df = df[
    [
        "source",
        "target",
        "clinicaltrial_positive",
    ]
].copy()

summary_rows = []
fold_summary_rows = []

for model_name, features in MODEL_FEATURES.items():
    pred, fold_metrics = fit_oof(
        df,
        features,
        y,
        folds,
    )

    oof_df[
        "pred_" + model_name
    ] = pred

    m = metric_triplet(
        y,
        pred,
    )

    summary_rows.append(
        {
            "model": model_name,
            "n_features": len(features),
            "oof_auroc": m["auroc"],
            "oof_auprc": m["auprc"],
            "oof_brier": m["brier"],
            "mean_fold_auroc":
                float(
                    fold_metrics[
                        "auroc"
                    ].mean()
                ),
            "sd_fold_auroc":
                float(
                    fold_metrics[
                        "auroc"
                    ].std(ddof=1)
                ),
            "mean_fold_auprc":
                float(
                    fold_metrics[
                        "auprc"
                    ].mean()
                ),
            "sd_fold_auprc":
                float(
                    fold_metrics[
                        "auprc"
                    ].std(ddof=1)
                ),
            "mean_fold_brier":
                float(
                    fold_metrics[
                        "brier"
                    ].mean()
                ),
        }
    )

    for _, fr in fold_metrics.iterrows():
        fold_summary_rows.append(
            {
                "model": model_name,
                "fold": int(fr["fold"]),
                "auroc": fr["auroc"],
                "auprc": fr["auprc"],
                "brier": fr["brier"],
                "n_test": int(fr["n_test"]),
                "n_positive_test":
                    int(
                        fr[
                            "n_positive_test"
                        ]
                    ),
            }
        )

    print(
        f"{model_name:<28} "
        f"AUROC={m['auroc']:.6f}  "
        f"AUPRC={m['auprc']:.6f}  "
        f"Brier={m['brier']:.6f}"
    )

summary = pd.DataFrame(summary_rows)

baseline_row = summary.loc[
    summary["model"] == "drug2ways_only"
].iloc[0]

summary[
    "delta_auroc_vs_drug2ways"
] = (
    summary["oof_auroc"]
    - baseline_row["oof_auroc"]
)

summary[
    "delta_auprc_vs_drug2ways"
] = (
    summary["oof_auprc"]
    - baseline_row["oof_auprc"]
)

summary[
    "delta_brier_vs_drug2ways"
] = (
    summary["oof_brier"]
    - baseline_row["oof_brier"]
)

summary = summary.sort_values(
    "oof_auroc",
    ascending=False,
).reset_index(drop=True)


# ================================================================
# Fit full model for standardized coefficients
# ================================================================

print("\n" + "=" * 96)
print("FULL-FUSION COEFFICIENTS")
print("=" * 96)

full_features = MODEL_FEATURES[
    "full_fusion"
]

full_model = make_model()

full_model.fit(
    df[full_features].astype(float).to_numpy(),
    y,
)

coef = (
    full_model
    .named_steps["logit"]
    .coef_[0]
)

coef_df = pd.DataFrame(
    {
        "feature": full_features,
        "standardized_logit_coefficient":
            coef,
        "odds_ratio_per_1SD":
            np.exp(coef),
    }
)

coef_df[
    "absolute_coefficient"
] = (
    coef_df[
        "standardized_logit_coefficient"
    ].abs()
)

coef_df = coef_df.sort_values(
    "absolute_coefficient",
    ascending=False,
).reset_index(drop=True)

print(
    coef_df[
        [
            "feature",
            "standardized_logit_coefficient",
            "odds_ratio_per_1SD",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


# ================================================================
# Paired stratified bootstrap using OOF predictions
# ================================================================

print("\n" + "=" * 96)
print("PAIRED STRATIFIED BOOTSTRAP")
print("=" * 96)

comparisons = [
    (
        "full_fusion",
        "drug2ways_only",
    ),
    (
        "full_fusion",
        "topology_only",
    ),
    (
        "full_plus_topology",
        "full_fusion",
    ),
    (
        "full_plus_topology",
        "topology_only",
    ),
]

bootstrap_summaries = []

for comp_id, (model_a, model_b) in enumerate(
    comparisons,
    start=1,
):
    print(
        f"{model_a} vs {model_b}"
    )

    raw = paired_stratified_bootstrap(
        y=y,
        pred_a=oof_df[
            "pred_" + model_a
        ].to_numpy(),
        pred_b=oof_df[
            "pred_" + model_b
        ].to_numpy(),
        n_boot=N_BOOT,
        seed=RANDOM_STATE + comp_id,
    )

    bootstrap_summaries.append(
        summarize_bootstrap(
            raw,
            model_a + "_vs_" + model_b,
        )
    )

bootstrap_summary = pd.concat(
    bootstrap_summaries,
    ignore_index=True,
)


# ================================================================
# Print concise summaries
# ================================================================

print("\n" + "=" * 96)
print("MODEL SUMMARY")
print("=" * 96)

print(
    summary[
        [
            "model",
            "n_features",
            "oof_auroc",
            "oof_auprc",
            "oof_brier",
            "delta_auroc_vs_drug2ways",
            "delta_auprc_vs_drug2ways",
            "delta_brier_vs_drug2ways",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\n" + "=" * 96)
print("BOOTSTRAP DECISION VIEW")
print("=" * 96)

print(
    bootstrap_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


# ================================================================
# Save
# ================================================================

oof_df.to_csv(
    OOF_OUT,
    index=False,
)

summary.to_csv(
    SUMMARY_OUT,
    sep="\t",
    index=False,
)

bootstrap_summary.to_csv(
    BOOTSTRAP_OUT,
    sep="\t",
    index=False,
)

coef_df.to_csv(
    COEF_OUT,
    sep="\t",
    index=False,
)

print("\nSaved:")
print(OOF_OUT)
print(SUMMARY_OUT)
print(BOOTSTRAP_OUT)
print(COEF_OUT)

print("\nDONE.")
