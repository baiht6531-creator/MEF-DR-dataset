import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(os.environ["MEFDR_PROJECT_ROOT"])

PAIR_FILE = (
    ROOT
    / "analysis_results/m2_mechanism_feature_diagnostic"
    / "custom_cycles_lmax3_m2_mechanism_feature_pairs.csv"
)

NETWORK_FILE = (
    ROOT
    / "results/networks/data/custom_network.tsv"
)

OUT_DIR = ROOT / "analysis_results/m4_grouped_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUT = OUT_DIR / "custom_cycles_lmax3_m4_grouped_validation_summary.tsv"
FOLD_OUT = OUT_DIR / "custom_cycles_lmax3_m4_grouped_validation_folds.tsv"
PAIR_OUT = OUT_DIR / "custom_cycles_lmax3_m4_grouped_validation_pairs.csv"

RANDOM_STATE = 2026
N_SPLITS = 5


def make_model(features):
    return Pipeline(
        steps=[
            (
                "preprocess",
                ColumnTransformer(
                    transformers=[
                        (
                            "numeric",
                            Pipeline(
                                steps=[
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            features,
                        ),
                    ],
                    remainder="drop",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    penalty="l2",
                    C=1.0,
                    solver="liblinear",
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


print("=" * 92)
print("M4 ROBUSTNESS: GROUPED VALIDATION + TOPOLOGY CONTROL")
print("CUSTOM / CYCLES / LMAX=3")
print("=" * 92)

df = pd.read_csv(PAIR_FILE)
net = pd.read_csv(NETWORK_FILE, sep="\t", dtype=str)

# Degree controls from the original network.
source_out_degree = net.groupby("source").size().to_dict()
target_in_degree = net.groupby("target").size().to_dict()

df["source_out_degree"] = df["source"].map(source_out_degree).fillna(0).astype(float)
df["target_in_degree"] = df["target"].map(target_in_degree).fillna(0).astype(float)
df["log1p_source_out_degree"] = np.log1p(df["source_out_degree"])
df["log1p_target_in_degree"] = np.log1p(df["target_in_degree"])

label_col = "clinicaltrial_positive"
y = pd.to_numeric(df[label_col], errors="raise").astype(int).to_numpy()

drug2ways = ["drug2ways_direction_score"]

complexity = [
    "log1p_number_of_paths",
    "log1p_terminal_genes",
    "log1p_supported_terminal_genes",
]

evidence = [
    "supported_path_fraction",
    "any_external_evidence",
    "causal_path_fraction",
    "exact_path_fraction",
    "exact_causal_path_fraction",
    "closure_causal_path_fraction",
    "exact_correlated_path_fraction",
    "closure_correlated_path_fraction",
    "terminal_gene_support_fraction",
    "evidence_class_diversity",
]

topology = [
    "log1p_source_out_degree",
    "log1p_target_in_degree",
]

models = {
    "drug2ways_only": drug2ways,
    "topology_only": topology,
    "complexity_only": complexity,
    "drug2ways_plus_complexity": drug2ways + complexity,
    "drug2ways_plus_evidence": drug2ways + evidence,
    "full_fusion": drug2ways + complexity + evidence,
    "full_plus_topology": drug2ways + complexity + evidence + topology,
}

required = {label_col, "source", "target"}
for cols in models.values():
    required.update(cols)

missing = sorted(required - set(df.columns))
if missing:
    raise ValueError("Missing required columns: " + ", ".join(missing))

print("Pairs =", len(df))
print("ClinicalTrials positives =", int(y.sum()))
print("ClinicalTrials negatives =", int((1 - y).sum()))
print("Unique drugs =", df["source"].nunique())
print("Unique diseases =", df["target"].nunique())

schemes = {
    "pair_stratified":
        StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        ),

    "drug_grouped":
        GroupKFold(n_splits=N_SPLITS),

    "disease_grouped":
        GroupKFold(n_splits=N_SPLITS),
}

fold_rows = []
summary_rows = []

pred_store = pd.DataFrame(
    {
        "source": df["source"].astype(str),
        "target": df["target"].astype(str),
        label_col: y,
    }
)

for scheme_name, splitter in schemes.items():

    print("\n" + "=" * 92)
    print("VALIDATION SCHEME:", scheme_name)
    print("=" * 92)

    if scheme_name == "pair_stratified":
        split_iter = splitter.split(df, y)
    elif scheme_name == "drug_grouped":
        split_iter = splitter.split(df, y, groups=df["source"])
    else:
        split_iter = splitter.split(df, y, groups=df["target"])

    splits = list(split_iter)

    for model_name, features in models.items():

        pred = np.full(len(df), np.nan, dtype=float)

        for fold, (train_idx, test_idx) in enumerate(splits, start=1):

            y_train = y[train_idx]
            y_test = y[test_idx]

            # Guard against a pathological grouped fold with one class only.
            if len(np.unique(y_train)) < 2:
                raise RuntimeError(
                    f"{scheme_name} fold {fold}: training set contains one class."
                )

            model = make_model(features)
            model.fit(df.iloc[train_idx], y_train)
            pred[test_idx] = model.predict_proba(df.iloc[test_idx])[:, 1]

            fold_auroc = (
                roc_auc_score(y_test, pred[test_idx])
                if len(np.unique(y_test)) == 2
                else np.nan
            )
            fold_auprc = average_precision_score(y_test, pred[test_idx])
            fold_brier = brier_score_loss(y_test, pred[test_idx])

            fold_rows.append(
                {
                    "validation_scheme": scheme_name,
                    "model": model_name,
                    "fold": fold,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "n_positive_test": int(y_test.sum()),
                    "positive_fraction_test": float(y_test.mean()),
                    "auroc": fold_auroc,
                    "auprc": fold_auprc,
                    "brier": fold_brier,
                }
            )

        if np.isnan(pred).any():
            raise RuntimeError(
                f"Missing OOF predictions for {scheme_name}/{model_name}."
            )

        overall_auroc = roc_auc_score(y, pred)
        overall_auprc = average_precision_score(y, pred)
        overall_brier = brier_score_loss(y, pred)

        pred_store[f"{scheme_name}__{model_name}"] = pred

        summary_rows.append(
            {
                "validation_scheme": scheme_name,
                "model": model_name,
                "n_features": len(features),
                "oof_auroc": overall_auroc,
                "oof_auprc": overall_auprc,
                "oof_brier": overall_brier,
            }
        )

        print(
            f"{model_name:28s} "
            f"AUROC={overall_auroc:.6f}  "
            f"AUPRC={overall_auprc:.6f}  "
            f"Brier={overall_brier:.6f}"
        )

summary = pd.DataFrame(summary_rows)
fold_df = pd.DataFrame(fold_rows)

# Within each validation scheme, compare against the Drug2ways-only baseline.
for metric in ["oof_auroc", "oof_auprc", "oof_brier"]:
    delta_col = metric.replace("oof_", "delta_") + "_vs_drug2ways"
    summary[delta_col] = np.nan

for scheme_name in schemes:
    mask = summary["validation_scheme"] == scheme_name

    base = summary.loc[
        mask & (summary["model"] == "drug2ways_only")
    ].iloc[0]

    summary.loc[mask, "delta_auroc_vs_drug2ways"] = (
        summary.loc[mask, "oof_auroc"] - base["oof_auroc"]
    )
    summary.loc[mask, "delta_auprc_vs_drug2ways"] = (
        summary.loc[mask, "oof_auprc"] - base["oof_auprc"]
    )
    summary.loc[mask, "delta_brier_vs_drug2ways"] = (
        summary.loc[mask, "oof_brier"] - base["oof_brier"]
    )

print("\n" + "=" * 92)
print("ROBUSTNESS SUMMARY")
print("=" * 92)

show = summary.sort_values(
    ["validation_scheme", "oof_auroc"],
    ascending=[True, False],
)

print(
    show.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\n" + "=" * 92)
print("KEY INTERPRETATION TARGETS")
print("=" * 92)

for scheme_name in schemes:
    sub = summary[summary["validation_scheme"] == scheme_name]
    best = sub.sort_values("oof_auroc", ascending=False).iloc[0]
    full = sub[sub["model"] == "full_fusion"].iloc[0]
    topo = sub[sub["model"] == "topology_only"].iloc[0]

    print(
        f"{scheme_name:18s} "
        f"best={best['model']} "
        f"AUROC={best['oof_auroc']:.6f}; "
        f"full_fusion={full['oof_auroc']:.6f}; "
        f"topology_only={topo['oof_auroc']:.6f}"
    )

summary.to_csv(SUMMARY_OUT, sep="\t", index=False)
fold_df.to_csv(FOLD_OUT, sep="\t", index=False)
pred_store.to_csv(PAIR_OUT, index=False)

print("\nSaved:")
print(SUMMARY_OUT)
print(FOLD_OUT)
print(PAIR_OUT)
print("\nDONE.")
