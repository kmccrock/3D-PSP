# 3D-PSP — Antibody surface-property descriptors for developability

A focused, hypothesis-driven analysis testing whether **frame-invariant 3D surface-property
descriptors** of the antibody Fv add predictive value for developability **beyond** MOE structural
descriptors and AbLang2 sequence embeddings.

**Data attribution.** The underlying antibody data are the Ginkgo Datapoints GDPa1 dataset
(<https://huggingface.co/datasets/ginkgo-datapoints/GDPa1>) and the GDPa3 held-out set, used under their
terms. The dataset itself is not redistributed here; the descriptors computed from it are adapted
material under CC BY-NC 4.0. See [DATA_LICENSE.md](DATA_LICENSE.md).

## Correction (November 2026)

SURFMAP 2.2.0 reads the PDB atom serial from four columns (`line[7:11]`) rather than five. The serial is
used as a dictionary key, so a five-digit serial is truncated and collides with an earlier particle: on a
surface with 11,000 or more particles, particles 11000..N overwrite particles 1000..(N-10000) with
coordinates from elsewhere on the surface. 67 of the 324 Fv surfaces here exceed that size. The defect is
present in SURFMAP v2.0.0, v2.1.0 and v2.2.0. It was found independently by another user, reported as
i2bc/SURFMAP issue #32, and fixed upstream in v2.2.1 (released 31 July 2026, commit `82fe277`), which reads
the field as `line[4:11]`. We pin and patch v2.2.0 rather than moving to v2.2.1 so that the exact base image
and the exact change are both on record. Reading the whole field instead of its last four characters is the
same correction, so the patched v2.2.0 image and SURFMAP v2.2.1 agree on these data.

The patch is applied during the image build in
[`feature_generation/pipeline/Dockerfile`](feature_generation/pipeline/Dockerfile) and is guarded: the
build fails if the upstream text is not exactly as expected.

All 324 structures were recomputed through the patched, version-pinned image, and every analysis was
rerun on the corrected descriptors.

| | corrected | original |
|---|---|---|
| descriptor matrix | `generated_output/rerun_fixed/features_3d.npz` | `generated_output/full_run/features_3d.npz` |
| modelling results | `model_building/results_corrected/` | `model_building/results/` |

The original artifacts are retained for comparison. **The manuscript reports the corrected run.**

## Hypothesis
Descriptors of Fv **surface-property distribution and co-localization** — especially *where*
charge, hydrophobicity, stickiness, and aggregation propensity co-occur on the surface — carry
developability-relevant information beyond MOE structural descriptors and AbLang2 sequence embeddings.

## The feature set
- **97 frozen 3D surface-graph descriptors.** Frame-invariant (each descriptor is a function only of
  great-circle angular distances between surface particles and of the channel values at those particles, so
  it is unchanged by molecular orientation), leakage-free per structure (no statistic is computed across
  antibodies), and de-correlated on the training set (effective dimensionality ≈ 19).
- The frozen list is `feature_generation/frozen_feature_list_3d.txt`; the feature matrix is
  `generated_output/full_run/features_3d.npz` (324 antibodies × 106 computed; modeling uses the frozen 97).
- **Descriptor families:** channel level + liability-tail percentiles; surface patches (count,
  largest-patch area fraction, total supra-threshold area); single-channel spatial autocorrelation
  (Moran's *I* at the patch scale); a charge dipole (great-circle angle between the intensity-weighted
  positive and negative charge centroids) and a per-channel spatial dispersion; and **cross-channel
  co-localization** (bivariate Moran's *I* + neighbourhood-aware enrichment) over six
  charge × hydrophobicity property pairs.
- The set was curated **y-blind and GDPa3-blind** (informed only by the GDPa1 training-set X correlation
  structure). That freeze, applied before any assay outcome was examined, is the contamination guard
  for the increment inference.

## Repository layout
```
3D-PSP/
  feature_generation/   3D surface-graph extractor (extract_features_3d.py) + a reproducible SURFMAP
                        pipeline (Docker + ANARCI / Bio3D / SURFMAP / SAP steps); frozen_feature_list_3d.txt
  analysis/             channel redundancy, effective-dimensionality, correlation-prune, group-structure
    mesh_comparison/    spherical projection vs a mesh of the molecular surface: distance agreement and
                        descriptors recomputed with geodesic neighbourhoods (Tables S11-S12)
  generated_output/
    full_run/           features_3d.npz (feature matrix), surface_particles_3d.npz (raw particle clouds),
                        input/ (Fv structures), membership.csv
  model_building/       stability-selection Lasso + block-joint permutation test (mb.py, run_modeling.py),
                        held-out GDPa3 evaluation (gdpa3_perblock.py), permutation nulls (perm_nulls.py),
                        results/ (metrics CSVs)
```

## Reproducing

### Feature extraction
From the consolidated SURFMAP `--keep` particle clouds:
```
python feature_generation/extract_features_3d.py \
  --particles_npz generated_output/full_run/surface_particles_3d.npz \
  --out generated_output/full_run/features_3d.npz
```
From raw Fv PDBs end-to-end, use the reproducible Docker pipeline (`feature_generation/run_3d.py`, built
from `feature_generation/pipeline/Dockerfile`): ANARCI numbering → Bio3D alignment → SURFMAP (`--keep`) →
SAP → consolidated particle clouds → features.

### Modeling
`model_building/mb.py` fits a standardized Lasso with stability selection and estimates the increment from
adding the 3D-PSP block via a **block-joint permutation test** (the block is shuffled jointly and the Lasso
λ is re-tuned on each shuffle), with **Holm** and **Benjamini–Hochberg** multiplicity control across the five
endpoints. GDPa1 cross-validation is the primary evidence; the distribution-shifted GDPa3 set (n ≈ 80) is
the out-of-distribution check. Results are written to `model_building/results/`.

**Data dependency.** The assay targets (GDPa1 / GDPa3) and the MOE + AbLang2 baseline features are
third-party (Ginkgo Datapoints GDPa benchmark) and are **not redistributed here**. `mb.py` expects them in a
`data/` directory placed **beside** this repository:
```
<parent>/
  3D-PSP/          # this repository
  data/train/      # GDPa1_v1.2_*.csv, MOE_properties.csv, ablang2_embeddings.csv
  data/test/       # GDPa3_in_GDPa1_format.csv, MOE_properties_test.csv, ablang2_embeddings_test.csv
```

## Endpoints
Five developability assays: **AC-SINS** (self-association), **HIC** (hydrophobic retention), **PR-CHO**
(polyreactivity), **Titer** (expression), **Tm2** (thermal stability).
