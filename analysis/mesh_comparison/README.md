# Mesh comparison

Reviewer 1 asked how well distances on SURFMAP's spherical projection approximate
path lengths over the molecular surface, particularly in the CDR grooves, and
whether the patch and Moran's *I* descriptors agree with a mesh-based model.
This directory holds the scripts and results behind Supporting Information
Tables S11 and S12.

The mesh is built directly from each structure: the solvent-accessible surface
at a 1.5 Å probe, extracted with marching cubes and reduced to its largest
connected component. Geodesic distance is Dijkstra over the mesh edge graph.
This is not the identical surface SURFMAP consumed — it is the solvent-accessible
rather than the solvent-excluded surface — so the angular values computed here
are not numerically identical to the published descriptors. The comparison
isolates the effect of the neighbourhood metric; the point set and channel values
are held fixed between the two constructions.

## Scripts

| Script | What it does |
| --- | --- |
| `../mesh_geodesic_compare.py` | Great-circle angle vs on-surface geodesic, at four neighbourhood scales. Writes the per-point file the scale and region summaries are derived from. |
| `../mesh_descriptor_compare.py` | Recomputes all 64 geometry-dependent descriptors on the mesh with geodesic neighbourhoods, and compares with the published values. |
| `../mesh_patch_floor.py` | Patch counts with and without a minimum component size, on the mesh and on SURFMAP's particle cloud. |
| `whole_surface_all.py` | Angle vs geodesic over the whole surface of every structure (Table S11, final row). |
| `summarize.py` | Full text report from `mesh_geodesic_compare.py`'s per-point output. |
| `summarize_descriptors.py` | Reproduces Table S12 and the patch-count floor figures from the CSVs here. |

## Results

| File | Contents |
| --- | --- |
| `scale_summary.csv` | Table S11, rows 1–4: Jaccard and rank correlation by neighbourhood scale. |
| `region_summary.csv` | Agreement at the descriptor scale by region, including CDR-H3 and CDR-L3 (Table S10). |
| `whole_surface_all.csv` | Per-structure whole-surface rank correlation, 324 structures (Table S11, final row). |
| `descriptor_agreement.csv` | Angular and geodesic descriptor values per structure and descriptor. |
| `descriptor_agreement_by_descriptor.csv` | Per-descriptor Spearman against the published values; the input to Table S12. |
| `patch_floor_final.csv` | Patch counts per structure, channel and region under three constructions, with and without the ten-vertex floor. |
| `floored_vs_published.csv` | The same comparison restricted to the pilot subset of 41 structures. |

`summarize.py` reads the full per-point file from `mesh_geodesic_compare.py`,
which is 38 MB and is not kept in the repository. `scale_summary.csv` and
`region_summary.csv` are the medians taken from it. Regenerate the full file
with `mesh_geodesic_compare.py` if the per-point distribution is needed.

`region_summary.csv` carries two different fractions below a rank correlation of
0.5, which are not interchangeable. `pct_source_points_below_0.5` is over the
individual sampled source points; `pct_structures_below_0.5` is over the 324
structures, each structure summarised by the median over its own source points
in that region first. The Supporting Information quotes the per-structure
figure: 18.8% of structures in CDR-H3, reported as 19%.

## Aggregation

Agreement is summarised one descriptor at a time: a Spearman correlation across
the 324 structures per descriptor, then the median within each family. Pooling
all descriptors into a single correlation inflates the result, because the
families differ in scale.

## Reproducibility

`whole_surface_all.py` draws 40 source vertices per structure at random, seeded
per structure from a CRC32 of the structure name. Per-structure values move by
about 0.005 under a different draw and the median across structures by about
0.001; the values behind the published figure are in `whole_surface_all.csv`.
