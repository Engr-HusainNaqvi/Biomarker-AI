# BiomarkerAI: machine-learning strategies for prognostic biomarker discovery in breast cancer (findings)

**Task:** from a tumour's genome-wide expression profile, discover a small, stable set of genes (a biomarker panel) that predicts how long a patient with breast cancer will live without dying of the disease, and show that it works in an independent cohort measured on a different platform.

**Data:** METABRIC (discovery; 1,978 patients, Illumina HT-12 microarrays, 646 breast-cancer deaths, median follow-up over 10 years) and TCGA-BRCA PanCanAtlas (external validation; 1,070 women, RNA-seq, 144 progression events, 82 disease-specific deaths, 150 deaths). Both come from cBioPortal; 14,346 genes are measured in both.

**Evaluation:** 5-fold cross-validation repeated 5 times (25 held-out splits) inside METABRIC, then every method is refitted on all of METABRIC, frozen, and applied once to TCGA-BRCA with no retuning.

**Hardware:** one Colab A100 runtime (12 CPU cores for the classical and stability-selection work, the GPU for the deep models).

---

## 1. Problem summary

**Domain:** cancer genomics and precision oncology. The task is survival analysis with high-dimensional predictors (p ≈ 14,000 genes ≫ n ≈ 2,000 patients), and the goal is feature discovery, not only prediction.

A prognostic biomarker panel is a short list of genes whose combined expression separates patients who will do well from those who will not. Commercial breast-cancer tests are built this way (Oncotype DX uses 16 cancer genes, MammaPrint 70, Prosigna/PAM50 50). Discovering such a panel from data is harder than it looks:

- **p ≫ n.** With 14,000 candidate genes and about 650 events, almost any selection procedure finds *some* genes, and the list changes from one resample to the next. Ein-Dor et al. (2005) showed that published breast-cancer signatures barely overlap for exactly this reason.
- **Prognosis in breast cancer is dominated by proliferation.** Venet et al. (2011) showed that most *random* gene sets of the same size are significantly prognostic in breast cancer, because so many genes correlate with proliferation. A panel is only interesting if it beats random signatures and adds information beyond proliferation and clinical stage.
- **Cross-platform transfer.** A panel learned on microarrays must still work on RNA-seq. Expression is standardised per gene within each cohort, so only relative expression transfers.
- **Censoring.** Most patients are alive at last follow-up, so the outcome is a censored time and the models must use survival losses (Cox partial likelihood) and survival metrics (Harrell's C, time-dependent AUC).

**Research question:** which machine-learning strategy discovers the most accurate *and* most stable compact prognostic panel, and does that panel transfer to an independent RNA-seq cohort better than the published commercial signatures, random signatures and clinical stage?

## 2. Data and protocol

| Item | Detail |
|---|---|
| Discovery | METABRIC (Curtis et al. 2012; Pereira et al. 2016), cBioPortal `brca_metabric`. 1,978 patients with expression and survival. Endpoint: **disease-specific survival** (death from breast cancer = event; death from other causes = censored), 646 events. |
| Validation | TCGA-BRCA PanCanAtlas (Hoadley et al. 2018), cBioPortal `brca_tcga_pan_can_atlas_2018`, 1,070 women with a primary-tumour RNA-seq profile. Endpoints follow the TCGA Clinical Data Resource (Liu et al. 2018), which recommends the **progression-free interval (PFI)** for BRCA because overall-survival follow-up is short: PFI 144 events (primary), DSS 82, OS 150. |
| Expression | METABRIC log2 intensities; TCGA log2(RSEM + 1), genes with median < 1 removed. 14,346 shared HGNC symbols, each **z-scored within its cohort**. |
| Clinical covariates | Age, T category (from tumour size), N category (from positive nodes), shared by both cohorts. |
| Internal protocol | Stratified 5-fold CV × 5 repeats (seed 2026). Every supervised step (gene screening, stability selection, tuning) is done inside the training fold only. Where a model needs tuning, a stratified 15% of the training fold is held out; the model is then refitted on the whole training fold. |
| External protocol | Each method is trained once on all of METABRIC with the same recipe, frozen, and scored on TCGA. No TCGA outcome is ever used for fitting or tuning. |
| Metrics | Harrell's C-index (primary), Uno's IPCW time-dependent AUC at 5 and 10 years (METABRIC) and 3 years (TCGA), hazard ratio per SD of risk score, Kaplan–Meier by risk tertile with log-rank test. |
| Statistics | CV: Nadeau–Bengio corrected resampled t-test and Wilcoxon signed-rank over the 25 paired splits. TCGA: 1,000 paired patient bootstraps for ΔC with 95% CI. |

## 3. Five candidate AI solutions (all implemented and benchmarked)

| # | Candidate | Family | Why it is a candidate |
|---|---|---|---|
| C1 | **Elastic-net Cox** (Cox partial likelihood + L1/L2, α = 0.5, λ path tuned on the validation split) on the 1,000 genes with the strongest univariate Cox score | penalised regression (LASSO / ridge / elastic net) | the standard sparse survival model; selects genes and predicts in one step |
| C2 | **Random survival forest** (300 trees, log-rank splits, min leaf 15) on the top 500 screened genes | tree ensemble / bagging | non-linear, interaction-aware, no tuning |
| C3 | **Gradient-boosted Cox** (XGBoost `survival:cox`, depth 3, early stopping) on the top 1,000 genes | boosting | strong tabular learner; gain importance gives a gene ranking |
| C4 | **DeepSurv** (MLP 1000→128→32→1, dropout, Cox loss, early stopping, 3-seed ensemble) | deep learning | tests whether a neural network finds non-linear prognostic structure |
| C5 | **Gene-module metagenes**: k-means clustering of the 2,000 most variable genes into 40 co-expression modules, module means as features, ridge Cox | clustering + dimensionality reduction | unsupervised biology-first strategy (pathway-like modules), robust to single-gene noise |

## 4. Five hybrid methods (and one revision, disclosed)

| # | Hybrid | What is combined |
|---|---|---|
| **HA** | **Consensus stability selection → ridge-Cox panel** | univariate Cox screening + Meinshausen–Bühlmann stability selection on 50 (CV) / 100 (final) random half-samples, run with **two different learners**: elastic-net Cox at a fixed λ that selects about 40 features, and gradient-boosted Cox (top 40 by gain). A feature enters the panel if its *averaged* selection frequency is ≥ 0.6; the panel is then refitted by ridge Cox. Ablations use each learner alone. |
| HB | **VAE-Cox** | a variational autoencoder on the 2,000 most variable genes, trained jointly with a Cox head on the 32-d latent mean (reconstruction + KL + Cox loss) |
| HC | **Stacked super-learner** | a ridge-Cox meta-learner fitted on the validation-split risk scores of C1–C5 |
| **HD** | **Clinico-genomic model** | the HA panel features plus age, T and N in one ridge Cox |
| HE | **ER-gated mixture of panels** | a 2-component Gaussian mixture on *ESR1* expression gives a data-driven ER status; separate HA panels are discovered in ER-positive and ER-negative tumours and combined in one gated ridge Cox |

### 4.1 HA v1 failed, and why HA v2 exists

The first version of HA (**v1**) selected *individual genes*. In METABRIC CV it reached C = 0.636, below the published signatures, and on TCGA it gave C = 0.555 (PFI). Its CV diagnostics (METABRIC only) showed why: breast-cancer prognosis is carried by a large block of tightly co-expressed proliferation genes. When stability selection resamples the data, the elastic-net picks a *different* member of that block each time, so no single proliferation gene reaches the 0.6 frequency threshold. The panel collapsed to 5 genes (*ENC1, S100P, ANGPT2, STAT5A, USP30*) and lost the proliferation signal entirely. This is the correlation-splitting problem of the lasso, and it is the same reason published signatures barely overlap (Ein-Dor et al. 2005).

**HA v2 (cluster-level consensus stability)** fixes this by running stability selection on *co-expression clusters* instead of genes:
1. Screen the top 1,000 genes by univariate Cox score (training fold only).
2. Cluster them by average linkage on 1 − |r|, cut at |r| = 0.5.
3. For each learner separately, count a cluster as selected in a half-sample if that learner picks *any* of its genes; average the two learners' cluster frequencies.
4. Clusters with averaged frequency ≥ 0.6 enter the panel (at least 3, at most 20 clusters). Each one is represented by a **metagene**: the mean of its up to 10 most frequently selected genes, each sign-aligned to the cluster's lead gene.
5. Fit a ridge Cox on the metagenes.

HD v2 and HE v2 use the HA v2 clusters in the same way.

**Disclosure.** I designed HA v2 *after* seeing the v1 TCGA result. I used only METABRIC diagnostics to design it, and I tuned no TCGA outcome. Even so, the TCGA numbers for the v2 methods are less "blind" than those for the other methods, so I report **both versions** everywhere. To keep compute in budget, HE v2 was run only in the external validation, not in the 25-split CV.

## 5. Baselines (same protocol, same folds)

- **Clinical**: ridge Cox on age, T, N.
- **Published signatures, refitted**: ridge Cox on the PAM50 genes (49 of 50 measured), the Oncotype DX 16 cancer genes (16), and the MammaPrint 70 genes (the symbols measured in both cohorts).
- **Published signatures, fixed weights**: an Oncotype-style recurrence score with the published group weights (Paik et al. 2004) on z-scored expression; a 5-gene proliferation score (the Oncotype proliferation group); *MKI67* alone.
- **Random-signature nulls** (Venet et al. 2011): 1,000 random 14-gene sets, plus 1,000 random sets arranged in the panel's cluster structure. Each is fitted with the same fixed ridge Cox on METABRIC and scored on TCGA PFI.

## 6. Results

### 6.1 Internal validation: METABRIC, 25 held-out splits

![METABRIC CV](figures/fig1_cv_cindex.png)

| Method | C-index (mean ± SD) | AUC 5 y | AUC 10 y | Final model better by (ΔC) | p (Nadeau–Bengio) | Final model wins |
|---|---|---|---|---|---|---|
| **HD v2: panel + age, T, N (final)** | **0.720 ± 0.023** | **0.784** | **0.748** | – | – | – |
| HD v1: gene panel + age, T, N | 0.696 ± 0.024 | 0.749 | 0.727 | +0.024 | 0.002 | 24/25 |
| C1 Elastic-net Cox | 0.692 ± 0.020 | 0.755 | 0.707 | +0.029 | 0.010 | 23/25 |
| HC Stacked super-learner | 0.688 ± 0.022 | 0.752 | 0.704 | +0.032 | 0.007 | 24/25 |
| C4 DeepSurv | 0.685 ± 0.020 | 0.746 | 0.706 | +0.036 | 0.008 | 24/25 |
| C3 XGBoost-Cox | 0.685 ± 0.023 | 0.745 | 0.700 | +0.036 | 0.005 | 25/25 |
| HB VAE-Cox | 0.683 ± 0.023 | 0.737 | 0.703 | +0.038 | 0.001 | 25/25 |
| C2 Random survival forest | 0.682 ± 0.024 | 0.745 | 0.692 | +0.039 | 0.006 | 24/25 |
| **HA v2 cluster-consensus panel (14 genes)** | 0.682 ± 0.020 | 0.736 | 0.696 | +0.039 | 0.0001 | 25/25 |
| PAM50 genes (refitted) | 0.672 ± 0.021 | 0.731 | 0.688 | +0.049 | 0.0002 | 25/25 |
| Oncotype DX 16 genes (refitted) | 0.671 ± 0.025 | 0.730 | 0.685 | +0.050 | 0.0005 | 25/25 |
| Oncotype-style RS (published weights) | 0.664 ± 0.024 | 0.721 | 0.676 | +0.056 | 0.0001 | 25/25 |
| C5 Gene-module metagenes | 0.657 ± 0.025 | 0.715 | 0.669 | +0.063 | 0.0001 | 25/25 |
| MammaPrint 70 genes (refitted) | 0.655 ± 0.020 | 0.709 | 0.667 | +0.065 | 0.0001 | 25/25 |
| Clinical (age, T, N) | 0.655 ± 0.025 | 0.699 | 0.681 | +0.066 | < 0.0001 | 25/25 |
| Ablation: stability, elastic-net only | 0.643 ± 0.026 | 0.679 | 0.662 | +0.078 | < 0.0001 | 25/25 |
| Ablation: stability, XGBoost only | 0.641 ± 0.025 | 0.680 | 0.657 | +0.080 | < 0.0001 | 25/25 |
| HA v1 gene-level consensus panel (5 genes) | 0.636 ± 0.027 | 0.672 | 0.654 | +0.084 | < 0.0001 | 25/25 |
| Proliferation score (5 genes) | 0.628 ± 0.024 | 0.665 | 0.640 | +0.093 | < 0.0001 | 25/25 |
| *MKI67* alone | 0.616 ± 0.026 | 0.651 | 0.627 | +0.104 | < 0.0001 | 25/25 |
| HE v1 ER-gated gene panels | 0.610 ± 0.021 | 0.645 | 0.622 | +0.111 | < 0.0001 | 25/25 |

- **HD v2 is the best model in METABRIC.** It beats every other method, including the same clinical model without the genes (ΔC = +0.066) and the elastic net. It wins 23 to 25 of the 25 paired splits against each method (all p ≤ 0.01).
- **The 14-gene HA v2 panel equals the much larger genomic learners.** It ties the random survival forest, XGBoost and VAE-Cox (C ≈ 0.68). It beats the refitted PAM50 (ΔC = +0.010, Wilcoxon p = 0.05), Oncotype DX (+0.011, p = 0.04), MammaPrint (+0.027, Nadeau–Bengio p = 0.03) and the fixed-weight Oncotype-style score (+0.018, p = 0.001). C1 is about 0.010 better (p = 0.27, not significant), but it uses about 30 genes in CV and 124 in the final model.
- **Cluster-level selection is what made the panel work.** Moving from genes to clusters raised the panel from 0.636 to 0.682 in CV and from 0.555 to 0.597 in TCGA (PFI ΔC = +0.041, one-sided p = 0.04; DSS +0.080, 95% CI 0.023–0.138). The gene-level single-learner ablations (C = 0.641–0.643) did no better than the gene-level consensus (0.636), and in TCGA the elastic-net-only ablation (0.608) beat it. The bottleneck was gene-level selection itself, not the choice or number of learners.
- **ER gating hurt.** Splitting a 646-event cohort into ER+ and ER− halves left too few events per half to select from (HE v1 0.610).

### 6.2 External validation: frozen models on TCGA-BRCA (RNA-seq)

![External forest plot](figures/fig2_external_forest.png)

| Method | PFI C (95% CI), primary | PFI AUC 3 y | HR per SD (PFI) | DSS C | OS C |
|---|---|---|---|---|---|
| **HD v2: panel + age, T, N (final)** | **0.660 (0.604–0.713)** | 0.673 | 1.77 | **0.730** | 0.674 |
| Clinical (age, T, N) | 0.659 (0.608–0.708) | 0.687 | 1.62 | 0.712 | 0.684 |
| HB VAE-Cox | 0.658 (0.611–0.706) | 0.657 | 1.53 | **0.753** | **0.695** |
| HD v1 | 0.649 (0.594–0.699) | 0.667 | 1.68 | 0.695 | 0.653 |
| HC Stacked super-learner | 0.640 (0.589–0.694) | 0.631 | 1.52 | 0.727 | 0.655 |
| C4 DeepSurv | 0.634 (0.578–0.690) | 0.625 | 1.49 | 0.721 | 0.657 |
| C1 Elastic-net Cox (124 genes) | 0.630 (0.577–0.683) | 0.624 | 1.54 | 0.712 | 0.649 |
| C2 Random survival forest | 0.629 (0.576–0.682) | 0.619 | 1.36 | 0.705 | 0.636 |
| C3 XGBoost-Cox | 0.622 (0.572–0.675) | 0.605 | 1.43 | 0.688 | 0.620 |
| HE v2 ER-gated cluster panels | 0.618 (0.561–0.675) | 0.606 | 1.48 | 0.704 | 0.642 |
| C5 Gene-module metagenes | 0.617 (0.566–0.668) | 0.605 | 1.32 | 0.684 | 0.624 |
| Oncotype DX 16 genes | 0.611 (0.554–0.663) | 0.592 | 1.29 | 0.673 | 0.618 |
| PAM50 genes | 0.601 (0.550–0.654) | 0.585 | 1.31 | 0.669 | 0.620 |
| MammaPrint 70 genes | 0.598 (0.548–0.650) | 0.589 | 1.28 | 0.667 | 0.616 |
| **HA v2 panel (14 genes)** | 0.597 (0.541–0.653) | 0.580 | 1.36 | 0.659 | 0.613 |
| Oncotype-style RS (published weights) | 0.590 (0.531–0.643) | 0.562 | 1.23 | 0.647 | 0.598 |
| Proliferation score (5 genes) | 0.559 (0.507–0.610) | 0.540 | 1.18 | 0.608 | 0.567 |
| HA v1 panel (5 genes) | 0.555 (0.503–0.615) | 0.551 | 1.32 | 0.578 | 0.561 |
| *MKI67* alone | 0.545 (0.495–0.592) | 0.526 | 1.18 | 0.576 | 0.546 |

(The XGBoost-only ablation selected exactly the same 5 genes as HA v1 on full METABRIC, so its TCGA numbers are identical; the elastic-net-only ablation scored 0.608.)

Paired bootstrap differences in TCGA (1,000 patient resamples, ΔC with 95% CI):

| Comparison | PFI | DSS | OS |
|---|---|---|---|
| HD v2 − PAM50 genes | **+0.058 (0.011, 0.106)** | +0.061 (−0.001, 0.126) | **+0.054 (0.003, 0.106)** |
| HD v2 − Oncotype DX 16 genes | +0.047 (−0.003, 0.097) | +0.056 (−0.008, 0.125) | **+0.056 (0.005, 0.110)** |
| HD v2 − MammaPrint 70 genes | **+0.062 (0.015, 0.108)** | **+0.064 (0.011, 0.117)** | **+0.060 (0.011, 0.106)** |
| HD v2 − Clinical only | +0.001 (−0.042, 0.042) | +0.017 (−0.031, 0.065) | −0.010 (−0.053, 0.034) |
| HD v2 − HB VAE-Cox | +0.001 (−0.049, 0.052) | −0.023 (−0.076, 0.033) | −0.021 (−0.076, 0.029) |
| HA v2 panel − PAM50 / Oncotype 16 / MammaPrint | −0.005 / −0.016 / −0.001, all CIs span 0 | −0.010 / −0.015 / −0.007 | −0.008 / −0.006 / −0.002 |
| HA v2 panel − Clinical only | −0.062 (−0.127, 0.008) | −0.054 (−0.136, 0.031) | −0.072 (−0.136, −0.001) |

What transfers, and what does not:
- **Clinical stage is as strong in TCGA as everything else combined.** No model beats age + T + N on TCGA PFI. TCGA tumours are smaller, more node-negative and followed for a much shorter time than METABRIC. Only 144 PFI events give confidence intervals about ±0.05 wide.
- **The final model beats all three commercial gene sets in TCGA.** It improves on refitted PAM50, Oncotype DX and MammaPrint by 0.047–0.064 in every endpoint. Six of nine CIs exclude zero, including all three for overall survival and MammaPrint in every endpoint. It is also the best model on PFI and second best on DSS.
- **The 14-gene panel on its own transfers about as well as the commercial signatures it was compared with,** within 0.016 of each, with every CI spanning zero. In METABRIC it was better than all of them. Like all genomic-only models here, it loses about 0.08 C going from microarray to RNA-seq.
- **VAE-Cox is the most portable genomic-only model** (DSS 0.753, OS 0.695). A latent space learned from 2,000 genes seems to absorb platform differences better than any sparse gene list.

### 6.3 Does the panel add information beyond proliferation and stage?

The test is a multivariable Cox model in TCGA (HR per SD of score, 95% CI). Both scores are frozen from METABRIC.

| Endpoint | **HA v2 panel** | 5-gene proliferation score | Age (per 10 y) | T | N |
|---|---|---|---|---|---|
| PFI (144 events) | **1.32 (1.04–1.68), p = 0.021** | 1.02 (0.81–1.28), p = 0.87 | 1.10, p = 0.14 | 1.40, p = 0.013 | 1.50, p < 0.001 |
| DSS (82 events) | **1.57 (1.14–2.17), p = 0.006** | 1.00 (0.73–1.36), p = 0.99 | 1.22, p = 0.023 | 1.28, p = 0.18 | 1.68, p < 0.001 |
| OS (150 events) | **1.27 (1.01–1.60), p = 0.042** | 1.04 (0.83–1.30), p = 0.73 | 1.49, p < 0.001 | 1.21, p = 0.14 | 1.55, p < 0.001 |

The panel stays an independent predictor in all three endpoints after adjusting for stage, age and a standard proliferation score. Once the panel is in the model, the proliferation score adds nothing. The panel therefore captures the proliferation axis and something beyond it.

![Kaplan–Meier by panel tertile](figures/fig5_km_tcga.png)

The panel alone splits TCGA patients into tertiles with different outcomes: log-rank p = 0.008 (PFI), 0.002 (DSS) and 0.04 (OS).

**By PAM50 subtype** (TCGA PFI): C = 0.71 in HER2-enriched (n = 78, 15 events), 0.56 in luminal A (499, 57), 0.50 in luminal B (197, 24) and 0.47 in basal-like (171, 25). Most of the panel's power is *between*-subtype risk ordering plus HER2-enriched tumours. It does not stratify basal-like or luminal B tumours, a known limitation of proliferation-driven signatures.

### 6.4 Random-signature null (Venet et al. 2011)

![Random null](figures/fig3_random_null.png)

Random signatures were fitted with the same fixed ridge on METABRIC and scored on TCGA PFI:
- **Gene-level null:** 97% of 1,000 random 14-gene signatures score above 0.5 in TCGA (mean C = 0.565). Venet's observation reproduces here: in breast cancer almost any gene set is prognostic. The panel (C = 0.587 in this fixed-ridge set-up) sits at the **75th percentile**, so on this test it is **not** distinguishable from random 14-gene sets.
- **Structure-matched null:** random gene sets arranged in the panel's cluster structure (one 10-gene metagene and four single genes; mean C = 0.541). Here the panel is at the **94.6th percentile** (empirical p ≈ 0.054).

So I do not claim that these 14 genes are better than chance as a gene list. What I do claim is narrower and is supported by the data:
- **Cluster-level selection beats gene-level selection** (6.1).
- **The panel's information is independent of stage and of a standard proliferation score** (6.3).
- **Adding it to the clinical model** gives the best model in METABRIC (+0.066 C over clinical, 25/25 splits). In TCGA, the combined model beats every commercial gene set but not clinical stage alone.

### 6.5 The panel and its stability

![Panel](figures/fig4_panel.png)

The final panel, fitted on all of METABRIC, has 5 co-expression clusters and 14 genes (Cox coefficient per SD of metagene):

| Cluster | Genes | Coef | Selection frequency (elastic net / XGBoost) | Biology |
|---|---|---|---|---|
| 1 | *RACGAP1, KIF20B, AURKA, CDCA5, TROAP, GTSE1, PTTG1, EZH2, FAM83D, CENPI* | **+0.37** | 0.83 / 1.00 | mitosis and cell-cycle progression: the proliferation axis that dominates breast-cancer prognosis (*AURKA* is part of the Genomic Grade Index; *EZH2* is a Polycomb oncogene linked to aggressive breast cancer) |
| 2 | *ENC1* | +0.26 | 1.00 / 0.95 | an actin-binding Kelch protein, reported as oncogenic in several solid tumours and less studied in breast cancer; it was the single most stable gene (25/25 CV panels) |
| 3 | *S100P* | +0.23 | 0.96 / 0.80 | a calcium-binding protein associated with invasion, metastasis and poor outcome in breast cancer |
| 4 | *ANGPT2* | +0.18 | 0.82 / 0.64 | angiopoietin-2, which drives vascular remodelling and angiogenesis |
| 5 | *STAT5A* | **−0.15** | 0.85 / 0.59 | the one protective cluster. Active STAT5 marks well-differentiated, prolactin-responsive luminal tumours and has been associated with favourable prognosis (Peck et al. 2011) |

![Panel stability](figures/fig6_panel_stability.png)

The panel was rediscovered in each of the 25 CV training sets:
- **Panel size:** 15.5 genes on average.
- **Gene overlap between any two panels:** mean Jaccard 0.30.
- **Most stable genes:** *ENC1* was selected in 25/25 panels, *S100P* in 23, *RACGAP1* in 22, *TROAP* in 20, *AURKA* and *KIF20B* in 18, and *STAT5A* in 17.

The gene lists vary, but the *biology* is reproducible. All 25 panels contained a proliferation cluster and *ENC1*, 23 contained *S100P*, and 17 contained the protective *STAT5A* (3 to 7 clusters per panel). The proliferation members that swap in and out (*ZWINT, CENPK, KIF4A, UBE2C, …*) are interchangeable markers of the same process. That is what the cluster-level design is meant to absorb.

## 7. Best method and justification

**Final model: HD v2.** It is the 14-gene, 5-cluster consensus-stability panel combined with age, T and N in one ridge Cox model.

- **Accuracy.** It is the best of 21 methods in METABRIC (C = 0.720, AUC 0.78 at 5 y and 0.75 at 10 y), beating each one in at least 23 of 25 paired splits. In TCGA it is the best on PFI and second on DSS.
- **Beats the commercial gene sets externally.** It outperforms PAM50, Oncotype DX and MammaPrint gene sets by +0.05–0.06 C on RNA-seq data it never saw.
- **Compact and interpretable.** Five features with a clear biological reading, against 16–70 genes for the commercial tests and 124 genes for the elastic net.
- **Stable by design.** Cluster-level selection keeps the same biological axes across resamples even when the individual genes change.
- **Honest limits.** In TCGA it is no better than clinical stage alone. As a gene list, the panel does not beat Venet's gene-level random-signature null. The panel adds independent information to stage, but most of the external accuracy still comes from the clinical variables.

**Runner-up for genomic-only use: HB VAE-Cox.** It is the most portable model across platforms (TCGA DSS 0.753) but is a black box.

## 8. Limitations

- **Revised design.** HA v2 was designed after one look at the TCGA results of v1 (section 4.1). Both versions are reported.
- **Different endpoints.** METABRIC is a 1977–2005 cohort with disease-specific survival and over 10 years of follow-up: the median time among censored patients is 145 months. TCGA has PFI with short follow-up. Treatments, assay platforms and endpoints all differ, which lowers every transferred C-index.
- **TCGA is small in events.** 82 DSS events and 144 PFI events give confidence intervals of about ±0.05. Several pairwise differences are therefore inconclusive, not negative.
- **Refitted signatures.** The commercial signatures were *refitted gene sets*, not the commercial assays, algorithms or cut-offs. The Oncotype-style score uses the published weights on z-scored data, not the RT-PCR assay.
- **Within-cohort z-scoring.** Scoring a new patient requires a reference cohort of the same platform.
- **Not tested clinically.** No prospective or treatment-specific validation (for example, endocrine therapy benefit) was done. This is a research prototype.

## 9. Mini-abstract

**Background.** Prognostic gene signatures for breast cancer are numerous, overlap little, and are often no better than random gene sets.

**Methods.** We benchmarked five machine-learning candidates and five hybrids for discovering a compact prognostic panel:
- *Candidates:* elastic-net Cox, random survival forest, XGBoost-Cox, DeepSurv and gene-module metagenes.
- *Hybrids:* consensus stability selection, VAE-Cox, stacking, clinico-genomic and ER-gated panels.

Methods were trained on METABRIC (n = 1,978, 646 breast-cancer deaths) with 25-split cross-validation, then frozen and tested once on TCGA-BRCA RNA-seq (n = 1,070).

**Results.**
- **Gene-level selection fails.** Gene-level stability selection collapsed because the lasso splits correlated proliferation genes across resamples.
- **Cluster-level selection recovers a compact panel.** Selecting co-expression clusters gave a 14-gene, 5-cluster panel (proliferation, *ENC1, S100P, ANGPT2*, protective *STAT5A*). In METABRIC it matched forests, boosting and deep models (C = 0.682) and beat refitted PAM50, Oncotype DX and MammaPrint gene sets.
- **The final model is best in METABRIC.** Combined with age, T and N it reached C = 0.720, significantly beating all 20 alternatives.
- **It beats the commercial gene sets in TCGA.** It outperformed all three commercial gene sets by 0.05–0.06 C (PFI 0.660, DSS 0.730), and the panel stayed independently prognostic after adjusting for stage and proliferation (DSS HR 1.57 per SD, p = 0.006).
- **Two limits.** It did not beat clinical stage alone in TCGA. As a gene list, it was not distinguishable from random 14-gene signatures.

**Conclusion.** Selecting co-expression clusters rather than single genes yields stable, compact and biologically readable breast-cancer biomarkers. Their main value is as an addition to clinical staging, not a replacement for it.

## 10. Reproducibility

The whole pipeline ran on one Colab A100 runtime (12 CPU cores):
- data preparation;
- 21 methods × 25 CV splits plus the external validation;
- statistics, the 2,000-fit random nulls and the figures.

Results are in `results/`:
- `cv_table.csv`, `cv_long.csv` and `cv_final_vs_all.csv` (internal validation);
- `external_table.csv` (TCGA);
- `panel.csv` and `summary.json` (panel, comparisons, nulls, multivariable models).

Seeds are fixed (2026).

## References

- Curtis C et al. (2012) The genomic and transcriptomic architecture of 2,000 breast tumours reveals novel subgroups. *Nature* 486:346–352.
- Pereira B et al. (2016) The somatic mutation profiles of 2,433 breast cancers refine their genomic and transcriptomic landscapes. *Nat Commun* 7:11479.
- Hoadley KA et al. (2018) Cell-of-origin patterns dominate the molecular classification of 10,000 tumors from 33 types of cancer. *Cell* 173:291–304.
- Liu J et al. (2018) An integrated TCGA pan-cancer clinical data resource to drive high-quality survival outcome analytics. *Cell* 173:400–416.
- Venet D, Dumont JE, Detours V (2011) Most random gene expression signatures are significantly associated with breast cancer outcome. *PLoS Comput Biol* 7:e1002240.
- Ein-Dor L et al. (2005) Outcome signature genes in breast cancer: is there a unique set? *Bioinformatics* 21:171–178.
- Meinshausen N, Bühlmann P (2010) Stability selection. *J R Stat Soc B* 72:417–473.
- Katzman JL et al. (2018) DeepSurv. *BMC Med Res Methodol* 18:24.
- Ishwaran H et al. (2008) Random survival forests. *Ann Appl Stat* 2:841–860.
- Paik S et al. (2004) A multigene assay to predict recurrence of tamoxifen-treated, node-negative breast cancer. *N Engl J Med* 351:2817–2826.
- van 't Veer LJ et al. (2002) Gene expression profiling predicts clinical outcome of breast cancer. *Nature* 415:530–536.
- Parker JS et al. (2009) Supervised risk predictor of breast cancer based on intrinsic subtypes. *J Clin Oncol* 27:1160–1167.
- Peck AR et al. (2011) Loss of nuclear localized and tyrosine phosphorylated Stat5 in breast cancer predicts poor clinical outcome and increased risk of antiestrogen therapy failure. *J Clin Oncol* 29:2448–2458.
- Nadeau C, Bengio Y (2003) Inference for the generalization error. *Mach Learn* 52:239–281.
- Uno H et al. (2007) Evaluating prediction rules for t-year survivors with censored regression models. *JASA* 102:527–537.
