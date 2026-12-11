import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(os.environ["MEFDR_PROJECT_ROOT"])

INPUT_FILE = (
    ROOT
    / "analysis_results/m2_mechanism_feature_diagnostic"
    / "custom_cycles_lmax3_m2_mechanism_feature_pairs.csv"
)

OUT_DIR = ROOT / "analysis_results/m4_mechanism_fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OOF_OUT = OUT_DIR / "custom_cycles_lmax3_m4_oof_predictions.csv"
SUMMARY_OUT = OUT_DIR / "custom_cycles_lmax3_m4_cv_summary.tsv"
BOOT_OUT = OUT_DIR / "custom_cycles_lmax3_m4_paired_bootstrap.tsv"
COEF_OUT = OUT_DIR / "custom_cycles_lmax3_m4_full_model_coefficients.tsv"


RANDOM_STATE = 2026
N_SPLITS = 5
N_BOOT = 2000


print("=" * 88)
print("M4 MECHANISM-FEATURE FUSION")
print("CUSTOM / CYCLES / LMAX=3")
print("=" * 88)


df = pd.read_csv(INPUT_FILE)

label_col = "clinicaltrial_positive"

complexity_features = [
    "log1p_number_of_paths",
    "log1p_terminal_genes",
    "log1p_supported_terminal_genes",
]

evidence_features = [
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

drug2ways_features = [
    "drug2ways_direction_score",
]

models = {
    "drug2ways_only":
        drug2ways_features,

    "drug2ways_plus_complexity":
        drug2ways_features
        + complexity_features,

    "drug2ways_plus_evidence":
        drug2ways_features
        + evidence_features,

    "complexity_plus_evidence":
        complexity_features
        + evidence_features,

    "full_fusion":
        drug2ways_features
        + complexity_features
        + evidence_features,
}


required = {label_col}
for cols in models.values():
    required.update(cols)

missing = sorted(required - set(df.columns))
if missing:
    raise ValueError(
        "Missing required columns: "
        + ", ".join(missing)
    )

y = pd.to_numeric(
    df[label_col],
    errors="raise",
).astype(int).to_numpy()

print("Pairs =", len(df))
print("ClinicalTrials positives =", int(y.sum()))
print("ClinicalTrials negatives =", int((1 - y).sum()))
print("Positive fraction =", round(float(y.mean()), 6))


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
                                    (
                                        "imputer",
                                        SimpleImputer(
                                            strategy="median"
                                        ),
                                    ),
                                    (
                                        "scaler",
                                        StandardScaler(),
                                    ),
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


cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

oof = pd.DataFrame(
    {
        "source": df["source"].astype(str),
        "target": df["target"].astype(str),
        label_col: y,
    }
)

fold_rows = []

print("\n" + "=" * 88)
print("RUNNING STRATIFIED 5-FOLD CV")
print("=" * 88)

for model_name, features in models.items():

    pred = np.zeros(len(df), dtype=float)

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(df, y),
        start=1,
    ):

        model = make_model(features)

        model.fit(
            df.iloc[train_idx],
            y[train_idx],
        )

        fold_pred = model.predict_proba(
            df.iloc[test_idx]
        )[:, 1]

        pred[test_idx] = fold_pred

        fold_rows.append(
            {
                "model": model_name,
                "fold": fold,
                "n_test": len(test_idx),
                "n_positive_test":
                    int(y[test_idx].sum()),
                "auroc":
                    roc_auc_score(
                        y[test_idx],
                        fold_pred,
                    ),
                "auprc":
                    average_precision_score(
                        y[test_idx],
                        fold_pred,
                    ),
                "brier":
                    brier_score_loss(
                        y[test_idx],
                        fold_pred,
                    ),
            }
        )

    oof[model_name] = pred

    print(
        f"{model_name:30s} "
        f"AUROC={roc_auc_score(y, pred):.6f}  "
        f"AUPRC={average_precision_score(y, pred):.6f}  "
        f"Brier={brier_score_loss(y, pred):.6f}"
    )


fold_df = pd.DataFrame(fold_rows)

summary_rows = []

baseline_name = "drug2ways_only"
baseline_pred = oof[baseline_name].to_numpy()

for model_name in models:
    pred = oof[model_name].to_numpy()

    summary_rows.append(
        {
            "model": model_name,
            "n_features":
                len(models[model_name]),
            "oof_auroc":
                roc_auc_score(y, pred),
            "oof_auprc":
                average_precision_score(y, pred),
            "oof_brier":
                brier_score_loss(y, pred),
            "mean_fold_auroc":
                fold_df.loc[
                    fold_df["model"] == model_name,
                    "auroc",
                ].mean(),
            "sd_fold_auroc":
                fold_df.loc[
                    fold_df["model"] == model_name,
                    "auroc",
                ].std(ddof=1),
            "mean_fold_auprc":
                fold_df.loc[
                    fold_df["model"] == model_name,
                    "auprc",
                ].mean(),
            "sd_fold_auprc":
                fold_df.loc[
                    fold_df["model"] == model_name,
                    "auprc",
                ].std(ddof=1),
            "mean_fold_brier":
                fold_df.loc[
                    fold_df["model"] == model_name,
                    "brier",
                ].mean(),
            "delta_auroc_vs_drug2ways":
                roc_auc_score(y, pred)
                - roc_auc_score(y, baseline_pred),
            "delta_auprc_vs_drug2ways":
                average_precision_score(y, pred)
                - average_precision_score(y, baseline_pred),
            "delta_brier_vs_drug2ways":
                brier_score_loss(y, pred)
                - brier_score_loss(y, baseline_pred),
        }
    )

summary = pd.DataFrame(summary_rows)


print("\n" + "=" * 88)
print("PAIRED STRATIFIED BOOTSTRAP VS DRUG2WAYS")
print("=" * 88)

rng = np.random.default_rng(RANDOM_STATE)

pos_idx = np.flatnonzero(y == 1)
neg_idx = np.flatnonzero(y == 0)

boot_rows = []

for model_name in models:

    if model_name == baseline_name:
        continue

    model_pred = oof[model_name].to_numpy()

    delta_auroc = []
    delta_auprc = []
    delta_brier = []

    for _ in range(N_BOOT):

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

        idx = np.concatenate([bp, bn])

        yb = y[idx]
        pb = baseline_pred[idx]
        pm = model_pred[idx]

        delta_auroc.append(
            roc_auc_score(yb, pm)
            - roc_auc_score(yb, pb)
        )

        delta_auprc.append(
            average_precision_score(yb, pm)
            - average_precision_score(yb, pb)
        )

        delta_brier.append(
            brier_score_loss(yb, pm)
            - brier_score_loss(yb, pb)
        )

    for metric, vals in [
        ("delta_auroc", delta_auroc),
        ("delta_auprc", delta_auprc),
        ("delta_brier", delta_brier),
    ]:

        vals = np.asarray(vals, dtype=float)

        boot_rows.append(
            {
                "model": model_name,
                "metric": metric,
                "mean_delta":
                    float(vals.mean()),
                "median_delta":
                    float(np.median(vals)),
                "ci95_lower":
                    float(np.quantile(vals, 0.025)),
                "ci95_upper":
                    float(np.quantile(vals, 0.975)),
                "probability_delta_gt_0":
                    float((vals > 0).mean()),
            }
        )

boot = pd.DataFrame(boot_rows)


print("\n" + "=" * 88)
print("FULL-FUSION COEFFICIENTS")
print("=" * 88)

full_features = models["full_fusion"]
full_model = make_model(full_features)
full_model.fit(df, y)

coef = (
    full_model
    .named_steps["clf"]
    .coef_[0]
)

coef_df = pd.DataFrame(
    {
        "feature": full_features,
        "standardized_logit_coefficient": coef,
        "odds_ratio_per_1SD": np.exp(coef),
        "absolute_coefficient": np.abs(coef),
    }
).sort_values(
    "absolute_coefficient",
    ascending=False,
)

print(
    coef_df[
        [
            "feature",
            "standardized_logit_coefficient",
            "odds_ratio_per_1SD",
        ]
    ].head(15).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


print("\n" + "=" * 88)
print("MODEL SUMMARY")
print("=" * 88)

print(
    summary.sort_values(
        "oof_auroc",
        ascending=False,
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


oof.to_csv(
    OOF_OUT,
    index=False,
)

summary.to_csv(
    SUMMARY_OUT,
    sep="\t",
    index=False,
)

boot.to_csv(
    BOOT_OUT,
    sep="\t",
    index=False,
)

coef_df.drop(
    columns=["absolute_coefficient"]
).to_csv(
    COEF_OUT,
    sep="\t",
    index=False,
)


print("\nSaved:")
print(OOF_OUT)
print(SUMMARY_OUT)
print(BOOT_OUT)
print(COEF_OUT)
print("\nDONE.")
