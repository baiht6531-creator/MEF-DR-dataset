# MEF-DR manuscript reproducibility materials

This repository distributes the analysis data and code bundle for the MEF-DR (Mechanism-Aware Evidence Fusion for Drug Repositioning) manuscript.

## Download and verify

The two archives are stored in the repository. The links below point to the same [fixed commit](https://github.com/baiht6531-creator/MEF-DR-dataset/tree/1a2f7c95af461da500ef70ec244809c19042bb25). Open each file and select **Download raw file**.

| File | Contents | SHA-256 |
| --- | --- | --- |
| [Code bundle](https://github.com/baiht6531-creator/MEF-DR-dataset/blob/1a2f7c95af461da500ef70ec244809c19042bb25/MEF-DR_GitHub_repository.zip) | Analysis scripts, candidate plotting scripts, a saved-results verifier, and file and result indexes | `2ba5cc3468dabf248385ca7420fd7d86ea4e935efa9bb5516797afa7909f6fff` |
| [Data archive](https://github.com/baiht6531-creator/MEF-DR-dataset/blob/1a2f7c95af461da500ef70ec244809c19042bb25/MEF-DR_data_release_candidate.tar.gz) | Network and mapping inputs, features, out-of-fold predictions, bootstrap outputs, timing records, and case-study source data | `01db25f7921ddac08cce74d149bdbc10fc77e6884387d0aa3b6a928faaa8c237` |

The earlier `v1` tag points to a README-only snapshot. Use the two archive links above to obtain the code and data.

## Verify the archived results

Download both files to the same directory. On Windows PowerShell:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'MEF-DR_GitHub_repository.zip','MEF-DR_data_release_candidate.tar.gz'
Expand-Archive -LiteralPath 'MEF-DR_GitHub_repository.zip' -DestinationPath .
tar -xzf 'MEF-DR_data_release_candidate.tar.gz'
Set-Location MEF-DR
python -m pip install -r requirements-verify.txt
python scripts/verify_saved_results.py --data-root ../MEF-DR-data
```

The verifier reads saved predictions and bootstrap outputs. It checks cohort and mapped-pair counts, 42 network/scheme/model metric rows, and 12 sensitivity settings using 24,000 stored bootstrap replicates. It performs no model fitting and writes no results.

## Locate the manuscript results

Paths below are relative to `MEF-DR-data/`.

| Manuscript result | Archive paths |
| --- | --- |
| Table 1 and analysis cohorts | `results/networks/data/`, `results/validation/`, `analysis_results/m4_lmax_sensitivity/` |
| Tables 3–4 and Figure 2 | `results/figure2_source/`, `analysis_results/m4_lmax_sensitivity/` |
| Table 5 and Figure 3 | `analysis_results/m4_cross_network_summary/m4_cross_network_performance_summary.tsv` |
| Section 3.2 primary pair-stratified bootstrap | `analysis_results/m4_mechanism_fusion/`, `analysis_results/m4_openbiolink_fusion/` |
| Table 6 grouped validation | `analysis_results/m4_grouped_validation/`, `analysis_results/m4_grouped_bootstrap/`, `analysis_results/m4_openbiolink_grouped_validation/` |
| Figure 4 sensitivity analyses | `supplementary/10_cv_consistency_fix/` |
| Figure 5 timing | `supplementary/09_complexity_runtime/`, `analysis_results/m4_e2e_formal_benchmark/` |
| Table 7 and Figure 6 case studies | `results/figure5_real_paths/`, `supplementary/05_literature_validation/` |

The main evaluation includes 8,455 candidate pairs for Custom and 4,727 for OpenBioLink, with 1,240 and 690 ClinicalTrials-supported pairs, respectively. The OpenBioLink mapping file has 5,151 rows and 5,130 unique supported pairs after identifier normalization and deduplication by drug–disease pair.

The manuscript's primary pair-stratified confidence intervals use the primary fusion outputs. Figure 4 uses the unified sensitivity outputs. At the reference setting, the two sensitivity panels share the same out-of-fold predictions and the corresponding bootstrap results.

The primary pair-stratified confidence intervals reported in manuscript Section 3.2 use the primary fusion outputs. Figure 4 uses the unified sensitivity outputs. The two sensitivity panels share the reference-setting out-of-fold predictions and associated bootstrap results.

## Reruns and provenance

See `docs/result_manifest.tsv` and `docs/file_manifest.tsv` inside the code bundle for the mapping between manuscript results, scripts, and archived files. The unified sensitivity analysis runner is included at `scripts/archived/run_mefdr_unified_cv.py`. The README inside the code bundle gives the invocation and historical dependency versions.

Some historical scripts retain server-specific paths, and some plotting scripts are candidate versions. `docs/release_status.md` describes the requirements for a full model rerun and exact figure regeneration. Third-party materials remain subject to their original providers' terms.
