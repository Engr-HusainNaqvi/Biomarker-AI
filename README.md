# Biomarker-AI: Machine Learning on Co-Expression Clusters Yields Stable Prognostic Gene Panels in Breast Cancer

**Project 13 · Husain Naqvi · 2026** · cancer genomics / survival analysis · [findings write-up](docs/FINDINGS.md) · [figure gallery](https://engr-husainnaqvi.github.io/Biomarker-AI/) · [live app](https://biomarker-studio.streamlit.app/)

Breast cancer has many published prognostic gene signatures. They overlap very little, and random gene sets are often just as prognostic as the published ones (Venet et al. 2011). This project asks:
- which machine-learning strategy discovers a **compact, stable** prognostic panel from genome-wide expression?
- does that panel still work on an independent cohort measured on a different platform?

**Set-up.**
- **Discovery:** METABRIC (1,978 patients, microarray, 646 breast-cancer deaths). Every method is evaluated with 5-fold CV × 5 repeats.
- **Validation:** the trained models are frozen and applied once to TCGA-BRCA (1,070 patients, RNA-seq).
- **Comparisons:** clinical stage, refitted PAM50 / Oncotype DX / MammaPrint gene sets, and random signatures.

<p align="center"><img src="docs/figures/fig2_external_forest.png" width="95%" alt="External validation on TCGA-BRCA"></p>

## Headline result

| Model | METABRIC CV C-index (25 splits) | TCGA PFI C (95% CI) | TCGA DSS C | TCGA OS C |
|---|---|---|---|---|
| Clinical (age, T, N) | 0.655 | 0.659 (0.608–0.708) | 0.712 | 0.684 |
| PAM50 genes (refitted) | 0.672 | 0.601 | 0.669 | 0.620 |
| Oncotype DX 16 genes (refitted) | 0.671 | 0.611 | 0.673 | 0.618 |
| MammaPrint 70 genes (refitted) | 0.655 | 0.598 | 0.667 | 0.616 |
| Elastic-net Cox (124 genes) | 0.692 | 0.630 | 0.712 | 0.649 |
| VAE-Cox (deep latent) | 0.683 | 0.658 | **0.753** | **0.695** |
| **Proposed panel: 14 genes in 5 co-expression clusters** | 0.682 | 0.597 | 0.659 | 0.613 |
| **Proposed final model: panel + age, T, N** | **0.720** | **0.660 (0.604–0.713)** | 0.730 | 0.674 |

- **Best model in METABRIC.** The final model beats all 20 alternatives, winning at least 23 of 25 paired splits against each (all p ≤ 0.01, corrected resampled t-test).
- **Beats the commercial gene sets on unseen RNA-seq data.** In TCGA it outperforms the PAM50, Oncotype DX and MammaPrint gene sets by **+0.05 to +0.06 C** in every endpoint; 6 of the 9 bootstrap CIs exclude zero.
- **Adds information beyond stage and proliferation.** In a multivariable Cox model the panel remains prognostic after adjusting for stage, age and a standard proliferation score (DSS HR 1.57 per SD, p = 0.006). The proliferation score adds nothing once the panel is included.
- **Honest limits.**
  - In TCGA the final model does **not** beat clinical stage alone (ΔC = +0.001).
  - As a gene list, the panel is not better than random 14-gene sets: it sits at the 75th percentile of Venet's null, and at the 94.6th of a structure-matched null.

## Main methodological finding: select clusters, not genes

<p align="center"><img src="docs/figures/fig4_panel.png" width="85%" alt="The 14-gene, 5-cluster panel"></p>

**Gene-level stability selection failed.** Breast-cancer prognosis is carried by a large block of co-expressed proliferation genes, and the lasso picks a different member of that block in each resample. As a result, no proliferation gene became "stable", and the panel collapsed to 5 genes (CV C = 0.636).

**Running stability selection on co-expression clusters fixed this** (CV 0.682; TCGA DSS +0.08 C over the gene-level version). The resulting panel is biologically readable:
- a **proliferation/mitosis** metagene (*AURKA, RACGAP1, EZH2, PTTG1, …*);
- **ENC1**, **S100P** and **ANGPT2** (angiogenesis);
- a protective **STAT5A** (luminal differentiation).

The clusters reappeared in all 25 CV training sets even though the individual genes changed. The gene-level version is reported alongside the cluster version throughout, because the redesign came after looking at its TCGA result ([FINDINGS §4.1](docs/FINDINGS.md)).

## Methods compared

| | Methods |
|---|---|
| **5 candidates** | elastic-net Cox (own FISTA solver), random survival forest, XGBoost-Cox, DeepSurv, k-means gene-module metagenes |
| **5 hybrids** | consensus stability selection (elastic net + XGBoost), VAE-Cox, stacked super-learner, clinico-genomic model, ER-gated panels |
| **Baselines** | clinical stage; PAM50, Oncotype DX and MammaPrint gene sets; an Oncotype-style score with published weights; a proliferation score; *MKI67*; 2,000 random signatures |

**Statistics:**
- METABRIC: Nadeau–Bengio corrected t-test and Wilcoxon over the 25 splits.
- TCGA: paired bootstrap ΔC.
- Also: Uno time-dependent AUC, multivariable Cox, Kaplan–Meier with log-rank test, and subtype-stratified C-index.

All computation ran on one Colab A100 runtime.

## Live app: Biomarker Studio
Upload a cohort's expression table (CSV/TSV, genes × samples or samples × genes), or use 150 TCGA demo tumours. The app shows:
- the panel risk score and METABRIC-based risk tertile;
- predicted 5- and 10-year disease-specific survival;
- each cluster's contribution to one tumour's score;
- the C-index and Kaplan–Meier curves on your own outcomes.

If age, T and N columns are present, it switches to the clinico-genomic model. Link: **https://biomarker-studio.streamlit.app/**. Research prototype: not a medical device and not for clinical decisions.

## Data and licence
- **Data:**
  - METABRIC (Curtis et al. 2012, *Nature*; Pereira et al. 2016, *Nat Commun*);
  - TCGA-BRCA PanCanAtlas (Hoadley et al. 2018, *Cell*; Liu et al. 2018, *Cell*);
  - both as distributed by cBioPortal.

  Only the 150 de-identified TCGA demo profiles for the 14 panel genes are redistributed (in the app).
- **Licence:** © 2026 Husain Naqvi, **All Rights Reserved**; see [LICENSE](LICENSE).
- **Source code:** this public repository holds the results, figures and write-up. Source code and the trained models are kept in a private repository; access for academic evaluation can be requested via GitHub (Engr-HusainNaqvi).
