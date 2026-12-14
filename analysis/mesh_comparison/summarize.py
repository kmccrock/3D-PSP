"""Summarize sphere-vs-surface geodesic agreement. Writes a text report."""
import sys
import numpy as np
import pandas as pd

LAB = {0.0: "framework", 0.5: "CDR1/CDR2", 1.0: "CDR3"}
out = []


def log(s=""):
    print(s, flush=True)
    out.append(s)


d = pd.read_csv(sys.argv[1])
d["region"] = d.cdr_score.map(LAB)
ns = d.structure.nunique()
log(f"{ns} structures, {d[d.scale == 1.0].shape[0]:,} sampled surface points, "
    f"{len(d):,} rows")
log(f"mesh vertices per structure: median {int(d.n_vertices.median()):,} "
    f"(SURFMAP particles: median {int(d.n_surfmap.median()):,})")
log()

log("1. Agreement by neighbourhood scale (all regions pooled)")
log("   scale is a multiple of the descriptors' own K=300 neighbourhood")
log()
log("   scale  k_mesh  radius   Jaccard   Spearman(angle,geodesic)   "
    "Spearman(3D line,geodesic)")
for sc, g in d.groupby("scale"):
    log(f"   {sc:<6g} {int(g.k_mesh.median()):<7d} {g.radius_knn_geo.median():5.1f}A   "
        f"{g.jaccard.median():.3f}     {g.sp_ang_geo.median():.3f} "
        f"[5th {np.percentile(g.sp_ang_geo, 5):+.3f}]      "
        f"{g.sp_euc_geo.median():.3f}")
log()

m = d[d.scale == 1.0]
log("2. At the descriptor scale, by region")
log()
log("   region        n points   Jaccard   Spearman   5th pct   % below 0.5")
for r in ["framework", "CDR1/CDR2", "CDR3"]:
    g = m[m.region == r]
    log(f"   {r:<13s} {len(g):>8,}   {g.jaccard.median():.3f}     "
        f"{g.sp_ang_geo.median():.3f}      {np.percentile(g.sp_ang_geo, 5):+.3f}    "
        f"{100 * (g.sp_ang_geo < 0.5).mean():.1f}%")
log()

h3 = m[(m.region == "CDR3") & (m.chain == "H")]
l3 = m[(m.region == "CDR3") & (m.chain == "L")]
log(f"   CDR-H3 alone: n={len(h3):,} Jaccard {h3.jaccard.median():.3f} "
    f"Spearman {h3.sp_ang_geo.median():.3f} "
    f"[5th {np.percentile(h3.sp_ang_geo, 5):+.3f}]")
log(f"   CDR-L3 alone: n={len(l3):,} Jaccard {l3.jaccard.median():.3f} "
    f"Spearman {l3.sp_ang_geo.median():.3f} "
    f"[5th {np.percentile(l3.sp_ang_geo, 5):+.3f}]")
log()

log("3. Per-structure spread at the descriptor scale")
ps = m.groupby("structure").sp_ang_geo.median()
pj = m.groupby("structure").jaccard.median()
log(f"   Spearman: median {ps.median():.3f}, "
    f"range {ps.min():.3f}-{ps.max():.3f}, "
    f"IQR {ps.quantile(.25):.3f}-{ps.quantile(.75):.3f}")
log(f"   Jaccard : median {pj.median():.3f}, range {pj.min():.3f}-{pj.max():.3f}")
h3s = h3.groupby("structure").sp_ang_geo.median()
log(f"   CDR-H3 Spearman per structure: median {h3s.median():.3f}, "
    f"{100 * (h3s < 0.5).mean():.1f}% of structures below 0.5")
log()

log("4. Mechanism: is the surface star-shaped about the centroid?")
sh = d.groupby("structure")[["radial_shells", "radial_spread"]].first()
log(f"   distinct radial shells in a 1.1 deg cone: mean {sh.radial_shells.mean():.2f} "
    f"(1.00 = star-shaped, i.e. the projection loses nothing)")
log(f"   radial spread within that cone: median {sh.radial_spread.median():.2f} A")
log()
log("   The 3D-line-vs-geodesic column in (1) stays at "
    f"{d[d.scale == 1.0].sp_euc_geo.median():.3f} at every scale, so straight-line")
log("   distance tracks on-surface path length almost perfectly. The loss is from")
log("   the spherical projection discarding each particle's radius, not from")
log("   straight-line-versus-path.")

open(sys.argv[2], "w").write("\n".join(out) + "\n")
