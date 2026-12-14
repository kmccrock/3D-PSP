"""
Sphere great-circle distance vs true on-surface geodesic distance.

Answers Reviewer 1 point 5, first half: how well do distances on SURFMAP's
spherical projection approximate path lengths over the molecular surface,
and specifically in the CDR grooves?

Method
------
For each aligned Fv structure:

  1. Build a molecular surface mesh directly from the structure. The field is
     f(x) = min_i(|x - c_i| - r_i) over heavy atoms with Bondi vdW radii;
     the isosurface at f = PROBE (1.5 A) is the solvent-accessible surface.
     Extracted with marching cubes, then reduced to its largest connected
     component so interior cavities are dropped.

     NOTE: this is the SAS, not MSMS's solvent-excluded surface. It is a mesh
     over the real 3D surface, which is what this comparison needs, but it is
     not the identical surface SURFMAP consumed. Stated, not implied.

  2. Geodesic distance = Dijkstra over the mesh edge graph with Euclidean edge
     lengths: the standard graph approximation to the true geodesic, which
     slightly overestimates it.

  3. Great-circle distance = angle between unit vectors from the structure
     centroid. This is exactly how SURFMAP's projection and our extractor
     (extract_features_3d.py, `_UV`) define position, and it discards the
     radius at which each particle sits.

  4. NEIGHBOURHOOD SCALE IS MATCHED BY AREA, not by raw K. The mesh is about
     3x denser than SURFMAP's particle cloud (about 31k vertices against a
     median 10.7k particles), so a raw K = 300 on the mesh would cover a
     third of the area that K_COLOC = 300 covers in the descriptors. For each
     structure the matched scale is

         k_mesh = round(300 * n_vertices / n_surfmap_particles)

     and results are reported at 0.25x, 1x, 2.5x and 6x of it, so the scale
     dependence is visible rather than hidden in one summary number.

  5. From uniformly sampled source vertices, three statistics per source and
     scale:

       jaccard     overlap of the k nearest-neighbour SETS under the two
                   metrics. Decision-relevant: our spatial descriptors
                   average over this neighbourhood, so it is the fraction of
                   particles the sphere and the surface agree belong in it.
       sp_ang_geo  rank correlation, great-circle angle vs geodesic. The
                   quantity the reviewer asked about.
       sp_euc_geo  rank correlation, 3D straight-line vs geodesic. A control:
                   it isolates how much of any disagreement comes from
                   discarding the radius (projection error) rather than from
                   straight-line-vs-path (path error).

     Region of each source comes from the nearest atom's B-factor in the
     aligned PDB: 0.0 framework, 0.5 CDR1/CDR2, 1.0 CDR3.

  6. Per structure it also records whether the surface is star-shaped about
     the centroid, which is the mechanism behind any projection error: how
     many distinct radial shells a narrow cone from the centroid meets.

Writes one row per (structure, source vertex, scale) so any summary can be
recomputed from the output without rerunning.

Usage:
  python mesh_geodesic_compare.py --aligned <02_aligned> --particles <npz>
                                  --out <csv> [--limit N] [--sources 300]
                                  [--spacing 0.7]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.stats import rankdata
from skimage.measure import marching_cubes

PROBE = 1.5          # A, solvent probe radius (MSMS/SURFMAP default)
PAD = 4.0            # A, bounding-box padding
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "F": 1.47,
       "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90}
VDW_DEFAULT = 1.70
K_COLOC = 300        # matches extract_features_3d.py K_COLOC
SCALES = (0.25, 1.0, 2.5, 6.0)
CONE = 0.02          # rad, ~1.1 deg, for the star-shape check


def read_pdb(path):
    """Heavy-atom coords, radii, per-atom CDR score (B-factor) and chain."""
    xyz, rad, bf, chain = [], [], [], []
    with open(path) as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            el = line[76:78].strip().upper() or line[12:16].strip()[:1].upper()
            if el in ("H", "D"):
                continue
            xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            rad.append(VDW.get(el, VDW_DEFAULT))
            bf.append(float(line[60:66]))
            chain.append(line[21])
    return (np.asarray(xyz, float), np.asarray(rad, float),
            np.asarray(bf, float), np.asarray(chain, "<U1"))


def build_surface(xyz, rad, spacing):
    """Marching-cubes solvent-accessible surface -> (verts, faces)."""
    lo = xyz.min(0) - (rad.max() + PROBE + PAD)
    hi = xyz.max(0) + (rad.max() + PROBE + PAD)
    gx = [np.arange(lo[d], hi[d] + spacing, spacing) for d in range(3)]
    shape = tuple(len(g) for g in gx)
    pts = np.stack(np.meshgrid(*gx, indexing="ij"), -1).reshape(-1, 3)
    tree = cKDTree(xyz)
    dist, idx = tree.query(pts, k=min(16, len(xyz)), workers=-1)
    field = (dist - rad[idx]).min(axis=1).reshape(shape)
    verts, faces, _, _ = marching_cubes(field, level=PROBE, spacing=(spacing,) * 3)
    return verts + lo, faces


def _adj(verts, faces, weighted):
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    w = (np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1) if weighted
         else np.ones(len(e)))
    n = len(verts)
    A = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return A.maximum(A.T)


def largest_component(verts, faces):
    """Keep only the outer surface shell."""
    ncomp, lab = connected_components(_adj(verts, faces, False), directed=False)
    if ncomp == 1:
        return verts, faces
    keep = np.flatnonzero(lab == np.bincount(lab).argmax())
    remap = -np.ones(len(verts), int)
    remap[keep] = np.arange(len(keep))
    faces = remap[faces[np.all(np.isin(faces, keep), axis=1)]]
    return verts[keep], faces


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else np.nan


def star_shape(uv, r, rng, n=400):
    """Distinct radial shells and radial spread inside a narrow cone."""
    tree = cKDTree(uv)
    probe = rng.choice(len(uv), min(n, len(uv)), replace=False)
    shells, spread = [], []
    for p in tree.query_ball_point(uv[probe], r=CONE):
        if len(p) < 2:
            continue
        rr = r[p]
        shells.append(len(set(np.round(rr / 2.0).astype(int))))
        spread.append(rr.max() - rr.min())
    if not shells:
        return np.nan, np.nan
    return float(np.mean(shells)), float(np.median(spread))


def process(path, n_surfmap, n_src, spacing, rng):
    xyz, rad, bf, chain = read_pdb(path)
    verts, faces = build_surface(xyz, rad, spacing)
    verts, faces = largest_component(verts, faces)
    nv = len(verts)
    k_match = int(round(K_COLOC * nv / n_surfmap))
    kmax = int(round(k_match * max(SCALES)))
    if nv < 2 * kmax + 10:
        return None, f"only {nv} vertices for kmax={kmax}"

    G = _adj(verts, faces, True)
    atree = cKDTree(xyz)
    _, nearest = atree.query(verts, workers=-1)
    vbf, vchain = bf[nearest], chain[nearest]

    cen = xyz.mean(0)
    rvec = verts - cen
    r = np.linalg.norm(rvec, axis=1)
    uv = rvec / r[:, None]
    shells, spread = star_shape(uv, r, rng)

    src = rng.choice(nv, size=min(n_src, nv), replace=False)
    geo = dijkstra(G, directed=False, indices=src)

    rows = []
    for i, s in enumerate(src):
        g = geo[i]
        ok = np.isfinite(g)
        ok[s] = False
        cand = np.flatnonzero(ok)
        if cand.size < 2 * kmax:
            continue
        ang = np.arccos(np.clip(uv[cand] @ uv[s], -1.0, 1.0))
        euc = np.linalg.norm(verts[cand] - verts[s], axis=1)
        gd = g[cand]
        for sc in SCALES:
            k = int(round(k_match * sc))
            if k < 10 or 2 * k >= cand.size:
                continue
            kn_a = np.argpartition(ang, k)[:k]
            kn_g = np.argpartition(gd, k)[:k]
            inter = np.intersect1d(kn_a, kn_g).size
            uni = np.union1d(kn_a, kn_g)
            rows.append((int(s), float(vbf[s]), str(vchain[s]), sc, k,
                         inter / (2 * k - inter),
                         spearman(ang[uni], gd[uni]),
                         spearman(euc[uni], gd[uni]),
                         float(np.median(gd[kn_g]))))
    return (rows, nv, k_match, shells, spread), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", required=True)
    ap.add_argument("--particles", required=True,
                    help="surface_particles_3d.npz, for SURFMAP particle counts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", type=int, default=300)
    ap.add_argument("--spacing", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()

    z = np.load(a.particles, allow_pickle=True)
    nsurf = {str(i): len(d["UV"]) for i, d in zip(z["ids"], z["particles"])}

    files = sorted(glob.glob(os.path.join(a.aligned, "*.pdb")))
    if a.limit:
        files = files[: a.limit]
    print(f"{len(files)} structures | sources={a.sources} spacing={a.spacing} "
          f"scales={SCALES}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    t0 = time.time()
    done = skipped = 0
    with open(a.out, "w") as fh:
        fh.write("structure,vertex,cdr_score,chain,scale,k_mesh,jaccard,"
                 "sp_ang_geo,sp_euc_geo,radius_knn_geo,n_vertices,n_surfmap,"
                 "radial_shells,radial_spread\n")
        for n, path in enumerate(files, 1):
            name = os.path.basename(path).replace(
                "_imgt_regions_combined_flsq.pdb", "")
            if name not in nsurf:
                skipped += 1
                print(f"[{n}/{len(files)}] SKIP {name}: no SURFMAP count", flush=True)
                continue
            rng = np.random.default_rng(a.seed + n)
            try:
                res, err = process(path, nsurf[name], a.sources, a.spacing, rng)
            except Exception as exc:                        # noqa: BLE001
                res, err = None, f"{type(exc).__name__}: {exc}"
            if res is None:
                skipped += 1
                print(f"[{n}/{len(files)}] SKIP {name}: {err}", flush=True)
                continue
            rows, nv, km, shells, spread = res
            for s, cs, ch, sc, k, jac, sag, seg, rad_k in rows:
                fh.write(f"{name},{s},{cs},{ch},{sc},{k},{jac:.6f},{sag:.6f},"
                         f"{seg:.6f},{rad_k:.4f},{nv},{nsurf[name]},"
                         f"{shells:.4f},{spread:.4f}\n")
            fh.flush()
            done += 1
            print(f"[{n}/{len(files)}] {name}: {nv} verts, k_match={km}, "
                  f"{len(rows)} rows, {(time.time()-t0)/n:.1f}s/struct", flush=True)
    print(f"done: {done} ok, {skipped} skipped, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
