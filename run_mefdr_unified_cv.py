#!/usr/bin/env python3
"""MEF-DR manuscript Tables 4 / 6A / 6B CV audit, read-only inputs.

This script reuses precomputed lmax2/3/4 feature tables and existing ClinicalTrials
counts; it does NOT rebuild paths and does NOT overwrite original analyses.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_D = ["drug2ways_direction_score"]
FEATURE_F = [
    "drug2ways_direction_score", "log1p_number_of_paths", "log1p_terminal_genes",
    "log1p_supported_terminal_genes", "supported_path_fraction",
    "terminal_gene_support_fraction", "any_external_evidence",
    "causal_path_fraction", "exact_path_fraction", "exact_causal_path_fraction",
    "closure_causal_path_fraction", "exact_correlated_path_fraction",
    "closure_correlated_path_fraction", "evidence_class_diversity",
]


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_features(root, network, lmax):
    name = network.lower()
    return root / "analysis_results" / "m4_lmax_sensitivity" / f"{name}_cycles_lmax{lmax}_m4_features.csv"


def get_trials(root, network):
    fn = "validation_custom.tsv" if network == "Custom" else "validation_openbiolink.tsv"
    return root / "results" / "validation" / "notebooks" / fn


def load_trials(path, network):
    ct = pd.read_csv(path, sep="\t", dtype=str)
    required = ("drugbank_id", "umls_cui", "n_trials") if network == "Custom" else ("cid_id", "do_id", "n_trials")
    if not set(required).issubset(ct.columns):
        raise ValueError(f"ClinicalTrials schema wrong at {path}: {set(required) - set(ct.columns)}")
    if network == "Custom":
        ct["source"] = "drugbank:" + ct["drugbank_id"].str.strip()
        ct["target"] = "UMLS:" + ct["umls_cui"].str.strip()
    else:
        cid = ct["cid_id"].str.strip().str.replace(r"\.0$", "", regex=True)
        ct["source"] = "PUBCHEM.COMPOUND:" + cid
        ct["target"] = ct["do_id"].str.strip()
    ct["n_trials"] = pd.to_numeric(ct["n_trials"], errors="coerce").fillna(0)
    return ct.groupby(["source", "target"], as_index=False)["n_trials"].max()


def labels_for(df, ct, threshold):
    positives = set(map(tuple, ct.loc[ct["n_trials"] >= threshold, ["source", "target"]].to_numpy()))
    return np.fromiter((int((a, b) in positives) for a, b in zip(df["source"], df["target"])), dtype=np.int8, count=len(df))


def load_features(path):
    df = pd.read_csv(path, dtype={"source": str, "target": str})
    req = ["source", "target", "clinicaltrial_positive"] + FEATURE_F
    missing = sorted(set(req) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns {missing}: {path}")
    if df.duplicated(["source", "target"]).any():
        raise ValueError(f"Duplicate pairs: {path}")
    df[FEATURE_F] = df[FEATURE_F].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(df[FEATURE_F].to_numpy(float)).all():
        raise ValueError(f"Nonfinite feature matrix: {path}")
    df["clinicaltrial_positive"] = pd.to_numeric(df["clinicaltrial_positive"], errors="raise").astype(int)
    return df


def fold_indices(y, seed):
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros((len(y), 1)), y))


def make_model():
    return Pipeline([
        ("scale", StandardScaler()),
        ("logit", LogisticRegression(solver="liblinear", max_iter=5000, random_state=2026)),
    ])


def run_oof(df, y, seed):
    folds = fold_indices(y, seed)
    preds = {}
    fold_ids = np.zeros(len(y), dtype=np.int8)
    for fold, (train, test) in enumerate(folds, start=1):
        fold_ids[test] = fold
    for name, cols in [("D", FEATURE_D), ("F", FEATURE_F)]:
        X = df[cols].to_numpy(float)
        p = np.full(len(df), np.nan, dtype=float)
        for train, test in folds:
            model = make_model()
            model.fit(X[train], y[train])
            p[test] = model.predict_proba(X[test])[:, 1]
        if not np.isfinite(p).all():
            raise ValueError("Unassigned OOF predictions")
        preds[name] = p
    return preds, fold_ids


def metrics(y, p):
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p))}


def bootstrap(y, d, f, n_boot, seed):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        md = metrics(y[idx], d[idx]); mf = metrics(y[idx], f[idx])
        rows.append({"bootstrap": b + 1, **{f"delta_{m}": mf[m] - md[m] for m in ("auroc", "auprc", "brier")}})
    out = pd.DataFrame(rows, columns=["bootstrap", "delta_auroc", "delta_auprc", "delta_brier"])
    stats = {}
    for m in ("auroc", "auprc", "brier"):
        vals = out[f"delta_{m}"].to_numpy(float)
        stats[f"delta_{m}_mean"] = float(np.mean(vals))
        stats[f"delta_{m}_ci95_lower"] = float(np.quantile(vals, 0.025))
        stats[f"delta_{m}_ci95_upper"] = float(np.quantile(vals, 0.975))
        stats[f"delta_{m}_probability_better"] = float(np.mean(vals < 0 if m == "brier" else vals > 0))
    return out, stats


def original_oof(root, network):
    if network == "Custom":
        return root / "analysis_results/m4_mechanism_fusion/custom_cycles_lmax3_m4_oof_predictions.csv", "drug2ways_only", "full_fusion"
    return root / "analysis_results/m4_openbiolink_fusion/openbiolink_cycles_lmax3_m4_oof_predictions.csv", "pred_drug2ways_only", "pred_full_fusion"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    root = Path(args.project_root)
    out_dir = Path(args.output)
    if args.n_boot < 10:
        raise ValueError("n-boot must be at least 10")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_A, summary_B, boot_frames, pred_frames, sources, checks = [], [], [], [], [], {}
    scenario_cache = {}
    for network in ("Custom", "OpenBioLink"):
        print(f"=== {network} ===", flush=True)
        ct_file = get_trials(root, network)
        if not ct_file.exists(): raise FileNotFoundError(ct_file)
        sources.append({"path": str(ct_file), "sha256": checksum(ct_file)})
        ct = load_trials(ct_file, network)
        dfs = {}
        for l in (2, 3, 4):
            path = get_features(root, network, l)
            if not path.exists(): raise FileNotFoundError(f"Missing precomputed lmax={l} features: {path}")
            sources.append({"path": str(path), "sha256": checksum(path)})
            dfs[l] = load_features(path)
        # Check L=3 original evaluation population and clinical labels against Table 4.
        df3 = dfs[3]
        y1 = labels_for(df3, ct, 1)
        y_saved = df3["clinicaltrial_positive"].to_numpy()
        assert np.array_equal(y1, y_saved), f"{network}: L=3 feature labels do not match ClinicalTrials >=1"
        original_file, col_d, col_f = original_oof(root, network)
        if not original_file.exists(): raise FileNotFoundError(original_file)
        sources.append({"path": str(original_file), "sha256": checksum(original_file)})
        orig = pd.read_csv(original_file)
        orig["source"] = orig["source"].astype(str); orig["target"] = orig["target"].astype(str)
        orig_pairs = set(zip(orig["source"], orig["target"]))
        l3_pairs = set(zip(df3["source"], df3["target"]))
        if len(orig) != len(df3) or orig_pairs != l3_pairs:
            raise RuntimeError(f"{network}: Table4 vs L3 candidate universe differ")
        key_to_label = {(a,b): int(y) for a,b,y in zip(orig["source"], orig["target"], orig["clinicaltrial_positive"])}
        if any(key_to_label[(a,b)] != y for a,b,y in zip(df3["source"], df3["target"], y1)):
            raise RuntimeError(f"{network}: Table4 vs L3 labels differ")
        orig_index = orig.set_index(["source", "target"])
        ordered = orig_index.loc[pd.MultiIndex.from_frame(df3[["source", "target"]])]
        # Run the L=3 main analysis once; reuse exactly for Table 6A threshold=1 and 6B L=3.
        scenario_cache[(network, 3, 1)] = (run_oof(df3, y1, args.seed), y1)
        (main_preds, main_folds), _ = scenario_cache[(network, 3, 1)]
        dev_d = float(np.max(np.abs(main_preds["D"] - ordered[col_d].to_numpy(float))))
        dev_f = float(np.max(np.abs(main_preds["F"] - ordered[col_f].to_numpy(float))))
        checks[network] = {
            "main_pairs": len(df3), "main_positives": int(y1.sum()),
            "max_abs_diff_vs_original_D": dev_d, "max_abs_diff_vs_original_F": dev_f,
            "strict_D_parity_1e-6": dev_d <= 1e-6,
            "F_near_parity_1e-4": dev_f <= 1e-4,
        }
        if dev_d > 1e-6 or dev_f > 1e-4:
            raise RuntimeError(f"{network}: baseline OOF parity failed! D={dev_d:.3g}, F={dev_f:.3g}. Stop before producing manuscript tables")
        print("  Table4 baseline OOF parity:", checks[network], flush=True)

        def eval_scenario(kind, parameter, df, y, memo_key):
            if memo_key in scenario_cache:
                (preds, folds), stored_y = scenario_cache[memo_key]
                assert np.array_equal(y, stored_y)
            else:
                preds, folds = run_oof(df, y, args.seed)
                scenario_cache[memo_key] = ((preds, folds), y)
            m_d = metrics(y, preds["D"]); m_f = metrics(y, preds["F"])
            row = {"network": network, "n_pairs": len(df), "n_positive": int(y.sum()), "cv_seed": args.seed, "n_boot": args.n_boot,
                   "drug2ways_auroc": m_d["auroc"], "drug2ways_auprc": m_d["auprc"], "drug2ways_brier": m_d["brier"],
                   "full_fusion_auroc": m_f["auroc"], "full_fusion_auprc": m_f["auprc"], "full_fusion_brier": m_f["brier"],
                   **{f"delta_{metric}": m_f[metric] - m_d[metric] for metric in ("auroc", "auprc", "brier")}}
            raw, bs = bootstrap(y, preds["D"], preds["F"], args.n_boot, args.seed + 777)
            row.update(bs)
            row["n_trials_threshold" if kind == "6A" else "lmax"] = parameter
            boot_frames.append(raw.assign(network=network, table=kind, condition=parameter))
            pred_frames.append(pd.DataFrame({"network": network, "table": kind, "condition": parameter, "source": df["source"], "target": df["target"], "label": y,
                                             "fold": folds, "pred_drug2ways": preds["D"], "pred_full_fusion": preds["F"]}))
            print(f"  Table {kind}, {parameter}: n={len(y)}, positives={int(y.sum())}, D={m_d['auroc']:.6f}, F={m_f['auroc']:.6f}", flush=True)
            return row

        for threshold in (1, 2, 3):
            y = labels_for(df3, ct, threshold)
            summary_A.append(eval_scenario("6A", threshold, df3, y, (network, 3, threshold)))
        for lmax in (2, 3, 4):
            df = dfs[lmax]
            y = df["clinicaltrial_positive"].to_numpy(dtype=np.int8)
            if not np.array_equal(y, labels_for(df, ct, 1)):
                raise RuntimeError(f"{network} L={lmax}: ClinicalTrials labels mismatch")
            summary_B.append(eval_scenario("6B", lmax, df, y, (network, lmax, 1)))

    a = pd.DataFrame(summary_A); b = pd.DataFrame(summary_B)
    all_pred = pd.concat(pred_frames, ignore_index=True)
    all_boot = pd.concat(boot_frames, ignore_index=True)
    # The same L3 evaluation must produce the exact same predictions for Table 6A>=1 and Table 6B L=3.
    for network in ("Custom", "OpenBioLink"):
        ap = all_pred.query("network == @network and table == '6A' and condition == 1").sort_values(["source", "target"]).reset_index(drop=True)
        bp = all_pred.query("network == @network and table == '6B' and condition == 3").sort_values(["source", "target"]).reset_index(drop=True)
        for col in ("label", "fold", "pred_drug2ways", "pred_full_fusion"):
            if not np.array_equal(ap[col].to_numpy(), bp[col].to_numpy()):
                raise RuntimeError(f"{network} 6A >=1 vs 6B L3 mismatch in {col}")
        ar = a[(a.network == network) & (a.n_trials_threshold == 1)].iloc[0]
        br = b[(b.network == network) & (b.lmax == 3)].iloc[0]
        for col in ["drug2ways_auroc", "full_fusion_auroc", "drug2ways_auprc", "full_fusion_auprc", "delta_auroc_ci95_lower", "delta_auroc_ci95_upper"]:
            if ar[col] != br[col]:
                raise RuntimeError(f"{network}: metric mismatch {col}")
        checks[network]["6A_baseline_equals_6B_L3_exact"] = True
    # Save only after all checks pass.
    a.to_csv(out_dir / "TABLE_6A_unified.tsv", sep="\t", index=False)
    b.to_csv(out_dir / "TABLE_6B_unified.tsv", sep="\t", index=False)
    all_pred.to_csv(out_dir / "unified_oof_predictions.csv", index=False)
    all_boot.to_csv(out_dir / "unified_bootstrap_replicates.tsv", sep="\t", index=False)
    provenance = {"status": "PASS", "seed": args.seed, "n_splits": 5, "n_boot": args.n_boot,
                  "source": "Existing L=2/3/4 path feature matrices and ClinicalTrials trial-count records; no paths re-enumerated",
                  "feature_D": FEATURE_D, "feature_F": FEATURE_F,
                  "pipeline": "StandardScaler + LogisticRegression(solver=liblinear, max_iter=5000, random_state=2026)",
                  "bootstrap": "paired class-stratified, seed=cv_seed+777", "python": platform.python_version(), "numpy": np.__version__,
                  "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                  "checks": checks, "inputs": sources,
                  "note": "The 6A baseline >=1 and 6B L=3 run shares exact OOF. Table 4 historical OOF is compared, not overwritten. CI is based on newly generated OOF."}
    (out_dir / "unified_audit_summary.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUCCESS: all comparisons passed, files saved to", out_dir, flush=True)


if __name__ == "__main__":
    main()
