# MEF-DR analysis code and data

This repository provides selected analysis scripts and archived data for the MEF-DR manuscript. The [data archive](./MEF-DR_data_release_candidate.tar.gz) contains the feature matrices, out-of-fold predictions, bootstrap outputs, and supporting source tables.

## Verify the archived results

From the repository root, download the data archive, check its SHA-256 digest against the value below, and extract it into the repository root.

    01db25f7921ddac08cce74d149bdbc10fc77e6884387d0aa3b6a928faaa8c237

In Windows PowerShell:

    Get-FileHash -Algorithm SHA256 -LiteralPath MEF-DR_data_release_candidate.tar.gz
    tar -xzf MEF-DR_data_release_candidate.tar.gz
    python -m pip install -r requirements-verify.txt
    python scripts/verify_saved_results.py --data-root MEF-DR-data

The verifier checks cohort counts, 42 model and validation summary rows, and 12 sensitivity settings using 24,000 archived bootstrap replicates. It reads the saved outputs and does not fit models.

## Analysis scripts

| Analysis | Scripts |
| --- | --- |
| Primary pair-stratified evaluation | [Custom](scripts/evaluate_custom_primary.py) and [OpenBioLink](scripts/evaluate_openbiolink_primary.py) |
| Drug- and disease-grouped validation | [Custom](scripts/evaluate_custom_grouped.py), [Custom grouped bootstrap](scripts/bootstrap_custom_grouped.py), and [OpenBioLink](scripts/evaluate_openbiolink_grouped.py) |
| Unified sensitivity analysis | [Sensitivity runner](scripts/run_mefdr_unified_cv.py) |

For the primary and grouped scripts, set the MEFDR_PROJECT_ROOT environment variable to a writable copy of the extracted data directory. These scripts write results into subdirectories of that copy. The OpenBioLink rerun also requires the compatible historical Drug2ways environment. The requirements file is for the saved-results verifier.

For the sensitivity runner, specify the extracted data directory and a separate output directory:

    python scripts/run_mefdr_unified_cv.py --project-root MEF-DR-data --output rerun-sensitivity --seed 2026 --n-boot 2000

The archived sensitivity audit records Python 3.8.20, NumPy 1.24.4, pandas 2.0.3, and scikit-learn 1.3.2. Primary performance estimates are under analysis_results/ in the data archive. The sensitivity outputs are under supplementary/10_cv_consistency_fix/. Third-party materials are subject to their original providers' terms.
