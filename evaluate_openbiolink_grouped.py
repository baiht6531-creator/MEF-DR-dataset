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
    / "analysis_results/m4_openbiolink_grouped_validation"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

OOF_OUT = (
    OUT_DIR
    / "openbiolink_cycles_lmax3_m4_grouped_oof_predictions.csv"
)

SUMMARY_OUT = (
    OUT_DIR
    / "openbiolink_cycles_lmax3_m4_grouped_validation_summary.tsv"
)

FOLDS_OUT = (
    OUT_DIR
    / "openbiolink_cycles_lmax3_m4_grouped_validation_folds.tsv"
)

BOOTSTRAP_OUT = (
    OUT_DIR
    / "openbiolink_cycles_lmax3_m4_grouped_paired_bootstrap_summary.tsv"
)

BOOTSTRAP_RAW_OUT = (
    OUT_DIR
    / "openbiolink_cycles_lmax3_m4_grouped_paired_bootstrap_raw.csv"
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


def metrics(y_true, pred):
    return {
        "auroc": float(roc_auc_score(y_true, pred)),
        "auprc": float(average_precision_score(y_true, pred)),
        "brier": float(brier_score_loss(y_true, pred)),
    }


def make_pair_stratified_splits(y):
    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    X_dummy = np.zeros((len(y), 1))
    return list(
        splitter.split(
            X_dummy,
            y,
        )
    )


def make_group_balanced_splits(df, group_col, y_col):
    """
    Robust deterministic grouped 5-fold assignment.

    Entire groups are kept within a single fold. We try multiple seeded
    greedy assignments and retain the best valid solution, where every
    test fold is non-empty and contains both positive and negative labels.

    This avoids dependence on StratifiedGroupKFold while remaining
    compatible with older scikit-learn versions.
    """
    stats = (
        df.groupby(group_col, sort=False)[y_col]
        .agg(["count", "sum"])
        .reset_index()
        .rename(
            columns={
                "count": "n",
                "sum": "n_pos",
            }
        )
    )

    stats["n_neg"] = (
        stats["n"] - stats["n_pos"]
    )

    if len(stats) < N_SPLITS:
        raise RuntimeError(
            f"Not enough unique groups in {group_col}: "
            f"{len(stats)} groups for {N_SPLITS} folds."
        )

    target_n = len(df) / N_SPLITS
    target_pos = float(df[y_col].sum()) / N_SPLITS
    target_neg = float(
        len(df) - df[y_col].sum()
    ) / N_SPLITS

    best = None
    best_score = np.inf

    max_attempts = 1000

    for attempt in range(max_attempts):
        rng = np.random.default_rng(
            RANDOM_STATE + 10007 * (attempt + 1)
        )

        work = stats.copy()
        work["_rand"] = rng.random(len(work))

        # Process the most influential groups first, with randomized
        # tie-breaking across attempts.
        work = work.sort_values(
            ["n", "n_pos", "n_neg", "_rand"],
            ascending=[False, False, False, True],
        ).reset_index(drop=True)

        fold_n = np.zeros(N_SPLITS, dtype=float)
        fold_pos = np.zeros(N_SPLITS, dtype=float)
        fold_neg = np.zeros(N_SPLITS, dtype=float)
        group_to_fold = {}

        # Guarantee that every fold receives at least one group.
        seed_fold_order = rng.permutation(N_SPLITS)

        for j in range(N_SPLITS):
            row = work.iloc[j]
            f = int(seed_fold_order[j])
            g = row[group_col]

            group_to_fold[g] = f
            fold_n[f] += float(row["n"])
            fold_pos[f] += float(row["n_pos"])
            fold_neg[f] += float(row["n_neg"])

        # Greedily place the remaining groups by minimizing the
        # GLOBAL imbalance after each candidate assignment.
        for j in range(N_SPLITS, len(work)):
            row = work.iloc[j]
            g = row[group_col]
            gn = float(row["n"])
            gp = float(row["n_pos"])
            gneg = float(row["n_neg"])

            candidate_scores = []

            for f in range(N_SPLITS):
                tn = fold_n.copy()
                tp = fold_pos.copy()
                tneg = fold_neg.copy()

                tn[f] += gn
                tp[f] += gp
                tneg[f] += gneg

                size_term = np.mean(
                    ((tn - target_n) / max(target_n, 1.0)) ** 2
                )
                pos_term = np.mean(
                    ((tp - target_pos) / max(target_pos, 1.0)) ** 2
                )
                neg_term = np.mean(
                    ((tneg - target_neg) / max(target_neg, 1.0)) ** 2
                )

                # Class balance gets slightly more weight.
                score = (
                    size_term
                    + 1.5 * pos_term
                    + 1.0 * neg_term
                )

                candidate_scores.append(score)

            min_score = min(candidate_scores)
            candidate_folds = [
                f
                for f, s in enumerate(candidate_scores)
                if abs(s - min_score) < 1e-15
            ]

            if len(candidate_folds) == 1:
                best_fold = candidate_folds[0]
            else:
                best_fold = int(
                    rng.choice(candidate_folds)
                )

            group_to_fold[g] = best_fold
            fold_n[best_fold] += gn
            fold_pos[best_fold] += gp
            fold_neg[best_fold] += gneg

        assigned_folds = df[group_col].map(
            group_to_fold
        ).to_numpy()

        valid = True
        splits = []

        for f in range(N_SPLITS):
            test_idx = np.flatnonzero(
                assigned_folds == f
            )
            train_idx = np.flatnonzero(
                assigned_folds != f
            )

            if len(test_idx) == 0:
                valid = False
                break

            y_test = df.iloc[test_idx][
                y_col
            ].to_numpy()

            y_train = df.iloc[train_idx][
                y_col
            ].to_numpy()

            if (
                len(np.unique(y_test)) < 2
                or len(np.unique(y_train)) < 2
            ):
                valid = False
                break

            splits.append(
                (
                    train_idx,
                    test_idx,
                )
            )

        if not valid:
            continue

        final_score = (
            np.mean(
                ((fold_n - target_n) / max(target_n, 1.0)) ** 2
            )
            + 1.5 * np.mean(
                ((fold_pos - target_pos) / max(target_pos, 1.0)) ** 2
            )
            + np.mean(
                ((fold_neg - target_neg) / max(target_neg, 1.0)) ** 2
            )
        )

        if final_score < best_score:
            best_score = final_score
            best = (
                splits,
                group_to_fold,
                fold_n.copy(),
                fold_pos.copy(),
                fold_neg.copy(),
            )

    if best is None:
        raise RuntimeError(
            f"Could not construct a valid {N_SPLITS}-fold grouped split "
            f"for {group_col} after {max_attempts} attempts."
        )

    splits, group_to_fold, fold_n, fold_pos, fold_neg = best

    print(
        f"\nGrouped split diagnostic: {group_col}"
    )
    for f in range(N_SPLITS):
        print(
            f"  fold {f + 1}: "
            f"n={int(fold_n[f])}, "
            f"positive={int(fold_pos[f])}, "
            f"negative={int(fold_neg[f])}"
        )

    return splits, group_to_fold



def fit_oof(df, features, y, splits):
    pred = np.full(len(df), np.nan, dtype=float)
    fold_rows = []

    X = df[features].astype(float).to_numpy()

    for fold_id, (train_idx, test_idx) in enumerate(
        splits,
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

        m = metrics(
            y[test_idx],
            fold_pred,
        )

        fold_rows.append(
            {
                "fold": fold_id,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_positive_test":
                    int(y[test_idx].sum()),
                "auroc": m["auroc"],
                "auprc": m["auprc"],
                "brier": m["brier"],
            }
        )

    if np.isnan(pred).any():
        raise RuntimeError(
            "OOF prediction contains NaN."
        )

    return pred, pd.DataFrame(fold_rows)


def sample_cluster_indices(df, cluster_col, rng):
    groups = df[cluster_col].astype(str).unique()

    sampled_groups = rng.choice(
        groups,
        size=len(groups),
        replace=True,
    )

    all_idx = []

    index_by_group = {
        g: np.flatnonzero(
            df[cluster_col].astype(str).to_numpy() == g
        )
        for g in groups
    }

    for g in sampled_groups:
        all_idx.append(
            index_by_group[g]
        )

    return np.concatenate(all_idx)


def sample_pair_stratified_indices(y, rng):
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)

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

    return np.concatenate(
        [sampled_pos, sampled_neg]
    )


def paired_bootstrap(
    df,
    y,
    pred_a,
    pred_b,
    validation_scheme,
    n_boot,
    seed,
):
    rng = np.random.default_rng(seed)

    raw_rows = []

    for b in range(n_boot):
        if validation_scheme == "pair_stratified":
            idx = sample_pair_stratified_indices(
                y,
                rng,
            )
            bootstrap_unit = "pair_stratified"

        elif validation_scheme == "drug_grouped":
            idx = sample_cluster_indices(
                df,
                "source",
                rng,
            )
            bootstrap_unit = "drug_cluster"

        elif validation_scheme == "disease_grouped":
            idx = sample_cluster_indices(
                df,
                "target",
                rng,
            )
            bootstrap_unit = "disease_cluster"

        else:
            raise ValueError(
                validation_scheme
            )

        yb = y[idx]

        # Some grouped bootstrap samples may rarely contain one class only.
        if len(np.unique(yb)) < 2:
            continue

        ma = metrics(
            yb,
            pred_a[idx],
        )
        mb = metrics(
            yb,
            pred_b[idx],
        )

        raw_rows.append(
            {
                "bootstrap": b + 1,
                "validation_scheme":
                    validation_scheme,
                "bootstrap_unit":
                    bootstrap_unit,
                "delta_auroc":
                    ma["auroc"] - mb["auroc"],
                "delta_auprc":
                    ma["auprc"] - mb["auprc"],
                "delta_brier":
                    ma["brier"] - mb["brier"],
            }
        )

    return pd.DataFrame(raw_rows)


def summarize_bootstrap(raw, comparison):
    rows = []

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

        rows.append(
            {
                "validation_scheme":
                    raw[
                        "validation_scheme"
                    ].iloc[0],
                "bootstrap_unit":
                    raw[
                        "bootstrap_unit"
                    ].iloc[0],
                "comparison":
                    comparison,
                "metric":
                    metric,
                "n_bootstrap_valid":
                    len(raw),
                "mean_delta":
                    float(np.mean(x)),
                "median_delta":
                    float(np.median(x)),
                "ci95_lower":
                    float(
                        np.quantile(
                            x,
                            0.025,
                        )
                    ),
                "ci95_upper":
                    float(
                        np.quantile(
                            x,
                            0.975,
                        )
                    ),
                "probability_better":
                    probability_better,
            }
        )

    return pd.DataFrame(rows)


# ================================================================
# Load data
# ================================================================

print("=" * 100)
print("OPENBIOLINK M4 GROUPED VALIDATION + GROUPED PAIRED BOOTSTRAP")
print("CYCLES / LMAX=3")
print("=" * 100)

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

df["source"] = df["source"].astype(str)
df["target"] = df["target"].astype(str)

df["clinicaltrial_positive"] = pd.to_numeric(
    df["clinicaltrial_positive"],
    errors="raise",
).astype(int)

y = df[
    "clinicaltrial_positive"
].to_numpy()

print("Pairs =", len(df))
print("Positives =", int(y.sum()))
print("Negatives =", int(len(y) - y.sum()))
print(
    "Unique drugs =",
    df["source"].nunique(),
)
print(
    "Unique diseases =",
    df["target"].nunique(),
)
print(
    "Duplicate source-target pairs =",
    int(
        df.duplicated(
            ["source", "target"]
        ).sum()
    ),
)


# ================================================================
# Prepare all features identically to the previous fusion script
# ================================================================

numeric_cols = [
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
]

for col in numeric_cols:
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
# Topology features
# ================================================================

network_file = choose_network()

print("\n" + "=" * 100)
print("BUILDING TOPOLOGY FEATURES")
print("=" * 100)
print("Network =", network_file)

graph = load_graph(
    str(network_file),
    "tsv",
)

df["source_out_degree"] = [
    graph.out_degree(s)
    if s in graph
    else 0
    for s in df["source"]
]

df["target_in_degree"] = [
    graph.in_degree(t)
    if t in graph
    else 0
    for t in df["target"]
]

df["log1p_source_out_degree"] = np.log1p(
    df["source_out_degree"]
)

df["log1p_target_in_degree"] = np.log1p(
    df["target_in_degree"]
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

all_features = sorted(
    {
        f
        for features in MODEL_FEATURES.values()
        for f in features
    }
)

if df[all_features].isna().any().any():
    bad = df[all_features].columns[
        df[all_features].isna().any()
    ].tolist()

    raise ValueError(
        "NaN in features: "
        + ", ".join(bad)
    )


# ================================================================
# Prepare validation schemes
# ================================================================

pair_splits = make_pair_stratified_splits(y)

drug_splits, drug_fold_map = (
    make_group_balanced_splits(
        df,
        group_col="source",
        y_col="clinicaltrial_positive",
    )
)

disease_splits, disease_fold_map = (
    make_group_balanced_splits(
        df,
        group_col="target",
        y_col="clinicaltrial_positive",
    )
)

SCHEMES = {
    "pair_stratified":
        pair_splits,

    "drug_grouped":
        drug_splits,

    "disease_grouped":
        disease_splits,
}


# ================================================================
# Run grouped CV
# ================================================================

print("\n" + "=" * 100)
print("RUNNING VALIDATION SCHEMES")
print("=" * 100)

summary_rows = []
fold_rows = []

oof_df = df[
    [
        "source",
        "target",
        "clinicaltrial_positive",
    ]
].copy()

for scheme_name, splits in SCHEMES.items():

    print("\n" + "-" * 100)
    print("VALIDATION SCHEME:", scheme_name)
    print("-" * 100)

    for model_name, features in MODEL_FEATURES.items():

        pred, fold_metrics = fit_oof(
            df,
            features,
            y,
            splits,
        )

        pred_col = (
            f"pred_{scheme_name}_{model_name}"
        )

        oof_df[pred_col] = pred

        m = metrics(
            y,
            pred,
        )

        summary_rows.append(
            {
                "validation_scheme":
                    scheme_name,
                "model":
                    model_name,
                "n_features":
                    len(features),
                "oof_auroc":
                    m["auroc"],
                "oof_auprc":
                    m["auprc"],
                "oof_brier":
                    m["brier"],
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
            fold_rows.append(
                {
                    "validation_scheme":
                        scheme_name,
                    "model":
                        model_name,
                    "fold":
                        int(fr["fold"]),
                    "n_train":
                        int(fr["n_train"]),
                    "n_test":
                        int(fr["n_test"]),
                    "n_positive_test":
                        int(
                            fr[
                                "n_positive_test"
                            ]
                        ),
                    "auroc":
                        fr["auroc"],
                    "auprc":
                        fr["auprc"],
                    "brier":
                        fr["brier"],
                }
            )

        print(
            f"{model_name:<28} "
            f"AUROC={m['auroc']:.6f}  "
            f"AUPRC={m['auprc']:.6f}  "
            f"Brier={m['brier']:.6f}"
        )

summary = pd.DataFrame(
    summary_rows
)

folds_df = pd.DataFrame(
    fold_rows
)

# Add delta columns within each validation scheme.
delta_frames = []

for scheme_name in SCHEMES:
    sub = summary[
        summary[
            "validation_scheme"
        ] == scheme_name
    ].copy()

    baseline = sub.loc[
        sub["model"] == "drug2ways_only"
    ].iloc[0]

    sub[
        "delta_auroc_vs_drug2ways"
    ] = (
        sub["oof_auroc"]
        - baseline["oof_auroc"]
    )

    sub[
        "delta_auprc_vs_drug2ways"
    ] = (
        sub["oof_auprc"]
        - baseline["oof_auprc"]
    )

    sub[
        "delta_brier_vs_drug2ways"
    ] = (
        sub["oof_brier"]
        - baseline["oof_brier"]
    )

    delta_frames.append(sub)

summary = pd.concat(
    delta_frames,
    ignore_index=True,
)

summary = summary.sort_values(
    [
        "validation_scheme",
        "oof_auroc",
    ],
    ascending=[
        True,
        False,
    ],
).reset_index(drop=True)


# ================================================================
# Paired bootstraps matched to validation unit
# ================================================================

print("\n" + "=" * 100)
print("RUNNING GROUP-MATCHED PAIRED BOOTSTRAPS")
print("=" * 100)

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
]

raw_boot_list = []
summary_boot_list = []

seed_counter = 0

for scheme_name in SCHEMES:
    print("\nScheme:", scheme_name)

    for model_a, model_b in comparisons:
        seed_counter += 1

        print(
            f"  {model_a} vs {model_b}"
        )

        raw = paired_bootstrap(
            df=df,
            y=y,
            pred_a=oof_df[
                f"pred_{scheme_name}_{model_a}"
            ].to_numpy(),
            pred_b=oof_df[
                f"pred_{scheme_name}_{model_b}"
            ].to_numpy(),
            validation_scheme=
                scheme_name,
            n_boot=N_BOOT,
            seed=
                RANDOM_STATE
                + seed_counter,
        )

        comparison = (
            f"{model_a}_vs_{model_b}"
        )

        raw["comparison"] = comparison

        raw_boot_list.append(raw)

        summary_boot_list.append(
            summarize_bootstrap(
                raw,
                comparison,
            )
        )

raw_boot = pd.concat(
    raw_boot_list,
    ignore_index=True,
)

bootstrap_summary = pd.concat(
    summary_boot_list,
    ignore_index=True,
)


# ================================================================
# Print concise decision-focused views
# ================================================================

print("\n" + "=" * 100)
print("ROBUSTNESS SUMMARY")
print("=" * 100)

print(
    summary[
        [
            "validation_scheme",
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

print("\n" + "=" * 100)
print("BOOTSTRAP DECISION VIEW")
print("=" * 100)

decision = bootstrap_summary[
    bootstrap_summary["comparison"].isin(
        [
            "full_fusion_vs_drug2ways_only",
            "full_fusion_vs_topology_only",
            "full_plus_topology_vs_full_fusion",
        ]
    )
].copy()

print(
    decision.to_string(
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

folds_df.to_csv(
    FOLDS_OUT,
    sep="\t",
    index=False,
)

bootstrap_summary.to_csv(
    BOOTSTRAP_OUT,
    sep="\t",
    index=False,
)

raw_boot.to_csv(
    BOOTSTRAP_RAW_OUT,
    index=False,
)

print("\nSaved:")
print(OOF_OUT)
print(SUMMARY_OUT)
print(FOLDS_OUT)
print(BOOTSTRAP_OUT)
print(BOOTSTRAP_RAW_OUT)

print("\nDONE.")
