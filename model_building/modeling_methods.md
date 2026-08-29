# Modeling methods (3D-PSP)

Plain description of what `mb.py` / `run_modeling.py` do. **Not a pre-registration.** There is no
primary/control endpoint split. **All five endpoints are tested symmetrically**, and
both cross-validation (GDPa1) and the external GDPa3 set are reported as meaningful evidence.

The one genuine contamination guard that stands on its own is the **feature set**, frozen using only the
training-set feature-correlation structure, blind to every assay outcome and to GDPa3
(`feature_generation/frozen_feature_list_3d.txt`, 97 features). The methods below are standard; where a choice
followed the reviewer audit it is tagged `[R#]`.

## Data
- **GDPa1** (train/CV, n≈244): five provided similarity-aware folds (`hierarchical_cluster_fold`, 0–4).
- **GDPa3** (external, n≈80): out-of-distribution (naturally occurring vs. clinical-stage), touched once for
  supervised evaluation. Reported as a meaningful external test under distribution shift, not a mere directional check.
- **Endpoints (all equal):** HIC, AC-SINS pH7.4, PR-CHO, Titer, Tm2. No primary/control designation.
- **Missing values:** dropped per-endpoint (no imputation). Report per-endpoint n, missing rate, and the CV-AUC
  of a logistic `missing ~ features` as an informative-missingness check `[R4]` (PR-CHO AUC≈0.67 → range-restriction caveat).

## Feature sets
MOE (46), AbLang2 (480), 3D-PSP (97); baseline MOE∪AbLang2; test MOE∪AbLang2∪3D; plus MOE∪3D, AbLang2∪3D, and
each block alone (descriptive).

## Model
Single Lasso: StandardScaler + LassoCV (inner-CV λ), fit on training rows only, nested in every split. No PCA or
correlation clustering at model time. Metric: Spearman ρ (pooled out-of-fold), with within-fold ρ mean±sd and a
fold-mean-centred pooled ρ reported as a between-cluster-inflation check `[R3]`.

## Q1 — increment
Δρ = ρ(MOE∪AbLang2∪3D) − ρ(MOE∪AbLang2), per endpoint. Significance by permutation: block-joint permute the 3D
block across antibodies, re-run the **entire** nested pipeline including inner-CV λ selection `[R2]`, 1000
shuffles, one-sided Phipson–Smyth p. This reproduces the added-dimensionality null (ρ(baseline) is constant
across shuffles); it is a marginal-exchangeability null, not the strict conditional test (knockoff/CRT) `[R1]`.
Holm and BH adjustment **across all five endpoints**. A rough MDE (Δρ≈0.06) is noted only as an interpretive
guide for nulls; no accept/reject threshold.

## Q2 — feature importance (stability selection)
Subsample GDPa1 training (200× half-samples), refit Lasso, count per-feature selection frequency, per endpoint,
in MOE∪3D (clean head-to-head) and the full union (floor) `[R5b]`. Threshold = permutation-calibrated noise
ceiling (block-joint 3D permutation, 95th percentile of the max 3D selection frequency under the null) `[R5a]`,
not the CPSS analytic bound. Read at the family level for correlated features; report coefficient signs.

## External — GDPa3
Train once on all GDPa1, predict GDPa3 once (no training resample). Paired bootstrap of the fixed GDPa3
antibodies (same resample for both models), 1000×, 2.5–97.5 percentile CI on each ρ and on Δρ. CI is
test-sampling variance only, conditional on the one fit; it does not capture distribution-shift bias.

## Results
`results/*_full.csv` + `run_full.log`. Reproduce: `python run_modeling.py all --full`.
