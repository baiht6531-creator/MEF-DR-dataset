"""Recompute published-style summaries from saved outputs without fitting models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

KEY = ["source", "target"]
METRICS = ["auroc", "auprc", "brier"]
MODELS = ["drug2ways_only", "topology_only", "complexity_only",
          "drug2ways_plus_complexity", "drug2ways_plus_evidence",
          "full_fusion", "full_plus_topology"]


def read(path):
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",",
                       float_precision="round_trip")


def score(y, p):
    return np.array([roc_auc_score(y, p), average_precision_score(y, p),
                     brier_score_loss(y, p)])


def close(actual, expected, title):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0,
                               err_msg=title)


def check_main(root):
    analysis = root / "analysis_results"
    reference = read(analysis / "m4_cross_network_summary" /
                     "m4_cross_network_performance_summary.tsv")
    for net, file, col in [
        ("Custom", "m4_grouped_validation/custom_cycles_lmax3_m4_grouped_validation_pairs.csv",
         "{scheme}__{model}"),
        ("OpenBioLink", "m4_openbiolink_grouped_validation/openbiolink_cycles_lmax3_m4_grouped_oof_predictions.csv",
         "pred_{scheme}_{model}"),
    ]:
        rows = read(analysis / file)
        if rows.duplicated(KEY).any():
            raise ValueError(f"Duplicate drug–disease pairs in {net}")
        for r in reference[reference.network == net].itertuples(index=False):
            pred = rows[col.format(scheme=r.validation_scheme, model=r.model)]
            close(score(rows.clinicaltrial_positive, pred),
                  [r.oof_auroc, r.oof_auprc, r.oof_brier],
                  f"{net} / {r.validation_scheme} / {r.model}")
    print(f"PASS: {len(reference)} archived network/scheme/model metric rows")


def check_sensitivity(root):
    folder = root / "supplementary" / "10_cv_consistency_fix"
    oof = read(folder / "unified_oof_predictions.csv")
    bootstrap = read(folder / "unified_bootstrap_replicates.tsv")
    for table, condition in [("6A", "n_trials_threshold"), ("6B", "lmax")]:
        for row in read(folder / f"TABLE_{table}_unified.tsv").itertuples():
            setting = getattr(row, condition)
            q = oof.query("network == @row.network and table == @table and condition == @setting")
            b = bootstrap.query("network == @row.network and table == @table and condition == @setting")
            if (len(q), int(q.label.sum()), len(b)) != (row.n_pairs, row.n_positive, row.n_boot):
                raise ValueError(f"Unexpected counts: {row.network}/{table}/{setting}")
            d = score(q.label, q.pred_drug2ways)
            f = score(q.label, q.pred_full_fusion)
            for prefix, values in [("drug2ways", d), ("full_fusion", f), ("delta", f-d)]:
                close(values, [getattr(row, f"{prefix}_{k}") for k in METRICS],
                      f"{row.network}/{table}/{setting}/{prefix}")
            for k in METRICS:
                close(b[f"delta_{k}"].quantile([.025,.975]),
                      [getattr(row, f"delta_{k}_ci95_{p}") for p in ("lower","upper")],
                      f"{row.network}/{table}/{setting}/{k} CI")
    for net in ("Custom", "OpenBioLink"):
        a = oof.query("network == @net and table == '6A' and condition == 1")
        b = oof.query("network == @net and table == '6B' and condition == 3")
        pd.testing.assert_frame_equal(
            a.drop(columns=["table", "condition"]).sort_values(KEY).reset_index(drop=True),
            b.drop(columns=["table", "condition"]).sort_values(KEY).reset_index(drop=True))
    print("PASS: 12 sensitivity settings, 24,000 bootstrap rows, shared reference OOF")


def check_cohorts(root):
    folder = root / "analysis_results" / "m4_lmax_sensitivity"
    for net, n, positive, source, target, mapped in [
        ("custom", 8455, 1240, "drugbank_id", "umls_cui", 9537),
        ("openbiolink", 4727, 690, "cid_id", "do_id", 5130),
    ]:
        x = read(folder / f"{net}_cycles_lmax3_m4_features.csv")
        labels = pd.read_csv(root / "results" / "validation" / "notebooks" /
                             f"validation_{net}.tsv", sep="\t", dtype=str)
        labels[[source, target]] = labels[[source, target]].apply(lambda c: c.str.strip())
        if net == "openbiolink":
            labels[source] = labels[source].str.replace(r"\.0$", "", regex=True)
        if (len(x), int(x.clinicaltrial_positive.sum()),
                len(labels.drop_duplicates([source, target]))) != (n, positive, mapped):
            raise ValueError(f"Unexpected cohort counts for {net}")
        print(f"PASS: {net}: {n} candidates, {positive} labels, {mapped} unique mapped pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    check_cohorts(args.data_root)
    check_main(args.data_root)
    check_sensitivity(args.data_root)
