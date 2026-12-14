"""Whole-surface angle-vs-geodesic agreement, ALL 324 structures.

Great-circle angle from the centroid vs mesh geodesic, correlated over every
reachable vertex, from each of 40 random source vertices; the median over
sources gives the per-structure value.  The source draw is seeded per structure
(CRC32 of the structure name), so the run is deterministic and shardable.
"""
import sys, argparse, zlib
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mesh_geodesic_compare as M

ap = argparse.ArgumentParser()
ap.add_argument("--aligned", required=True,
                help="directory of aligned Fv PDBs (work/02_aligned)")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--out", required=True)
a = ap.parse_args()

ALIGNED = Path(a.aligned)

out = Path(a.out)
done = set()
if out.exists():
    done = {ln.split(",")[0] for ln in out.read_text().splitlines()[1:] if ln.strip()}

pdbs = sorted(ALIGNED.glob("*.pdb"))[a.shard::a.nshard]
if not out.exists():
    out.write_text("structure,nv,median_spearman\n")

n = 0
for i, p in enumerate(pdbs, 1):
    if p.stem in done:
        continue
    xyz, rad, bf, chain = M.read_pdb(p)
    v, f = M.build_surface(xyz, rad, 0.7)
    v, f = M.largest_component(v, f)
    nv = len(v)
    G = M._adj(v, f, True)
    cen = xyz.mean(0)
    rvec = v - cen
    uv = rvec / np.linalg.norm(rvec, axis=1)[:, None]
    rng = np.random.default_rng(zlib.crc32(p.stem.encode()))
    src = rng.choice(nv, size=min(40, nv), replace=False)
    geo = dijkstra(G, directed=False, indices=src)
    vals = []
    for j, s in enumerate(src):
        g = geo[j]
        ok = np.isfinite(g); ok[s] = False
        c = np.flatnonzero(ok)
        ang = np.arccos(np.clip(uv[c] @ uv[s], -1.0, 1.0))
        vals.append(M.spearman(ang, g[c]))
    with out.open("a") as fh:
        fh.write("%s,%d,%.6f\n" % (p.stem, nv, float(np.median(vals))))
    n += 1
    if i % 10 == 0:
        print("[%d/%d] %s" % (i, len(pdbs), p.stem[:24]), flush=True)
print("%d new rows -> %s" % (n, out))
