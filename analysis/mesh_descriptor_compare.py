"""Patch and Moran's I descriptors: spherical projection vs mesh geodesic.

Answers Reviewer 1 point 5, second half: "do patch and Moran's I results agree
with a mesh-based model?"

Design
------
Both versions are computed on the SAME point set (the vertices of a mesh of the
molecular surface) carrying the SAME channel values. The only thing that differs
is how a neighbourhood is defined:

  angular   k nearest by great-circle angle from the structure centroid
            -- exactly what extract_features_3d.py does (its `_UV`)
  geodesic  k nearest by shortest path across the surface mesh

Holding points and channels fixed isolates the neighbourhood metric, which is
what the reviewer asked about. Because the point set is mesh vertices rather
than SURFMAP particles, the angular values here are not numerically identical
to the published descriptors; this measures the effect of the metric, not
reproduction of the published table.

Channels
--------
k_d_hydrophobicity, stickiness, circular_variance and SAP are constant within a
residue in SURFMAP's own output (verified: 144/144 residues), so they are
transferred to mesh vertices exactly, by nearest-residue lookup from the stored
partlist files. No scale table is re-implemented.

electrostatics is genuinely per-particle, so it is recomputed: pdb2pqr30 ->
inputgen --method=auto -> apbs -> multivalue, sampled at the mesh vertices.
These are SURFMAP's own commands; the resulting potential grid was verified
byte-identical to the one SURFMAP's compute_electrostatics module produces.

Scope
-----
Only geometry-dependent descriptors are compared. Channel means and percentiles
do not involve a neighbourhood and are identical by construction. The charge
dipole (wFv_elec_dipole_angdist) uses a weighted centroid on the sphere, which
has no geodesic analogue, and is neither a patch nor a Moran's I descriptor.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "feature_generation"))
import mesh_geodesic_compare as MG
import extract_features_3d as EF

ROOT = HERE.parent
RERUN = ROOT / "generated_output" / "rerun_fixed"
ALIGNED = RERUN / "work" / "02_aligned"
SURFMAP_DIR = RERUN / "work" / "03_surfmap"
SAP_DIR = RERUN / "work" / "04_surfmap_sap"
IMAGE = "3dpsp-featuregen:fixed"

CHEM = ["electrostatics", "k_d_hydrophobicity", "stickiness", "SAP"]
GEOM = "circular_variance"
SHORT = {"electrostatics": "elec", "k_d_hydrophobicity": "KD",
         "stickiness": "stick", "SAP": "SAP", "circular_variance": "CV"}
PAIRS = EF.PAIRS           # pipeline's own list
GREASY = EF.GREASY
PROP = {"electrostatics": "electrostatics", "k_d_hydrophobicity": "kyte_doolittle",
        "stickiness": "stickiness", "circular_variance": "circular_variance"}
CHARGE, CHARGE_TAU, CDR_CUTOFF = "electrostatics", 1.0, 0.25
K7, K_COLOC, N_PARTICLES_REF = 7, 300, 10715


def read_resids(path):
    """Per-atom (resseq, chain), filtered exactly as MG.read_pdb filters."""
    res, ch = [], []
    with open(path) as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            el = line[76:78].strip().upper() or line[12:16].strip()[:1].upper()
            if el in ("H", "D"):
                continue
            res.append(line[22:26].strip())
            ch.append(line[21])
    return np.asarray(res, "<U6"), np.asarray(ch, "<U1")

# ---------------------------------------------------------------- channels ---
def residue_values(path):
    """(chain, resnb) -> value, from a SURFMAP partlist. Verified constant."""
    out = {}
    with open(path) as fh:
        next(fh, None)
        for line in fh:
            p = line.split()
            if len(p) >= 6:
                out[(p[5], p[3])] = float(p[2])
    return out


def find_partlist(stem, channel):
    base = SAP_DIR if channel == "SAP" else SURFMAP_DIR
    tag = "sap_bfactor" if channel == "SAP" else PROP[channel]
    for d in base.glob(f"{stem}*"):
        hits = list(d.glob(f"*_{tag}_partlist.out"))
        if hits:
            return hits[0]
    return None


def transfer_channels(stem, xyz, atom_keys, verts):
    """Per-residue channels at mesh vertices.

    Only residues that carry surface particles appear in SURFMAP's partlist;
    buried residues do not. Each vertex is therefore assigned from the nearest
    atom belonging to a residue the partlists actually cover, rather than the
    nearest atom overall.
    """
    rvs = {}
    for ch in ("k_d_hydrophobicity", "stickiness", "SAP", GEOM):
        f = find_partlist(stem, ch)
        if f is None:
            return None, f"missing partlist for {ch}"
        rvs[ch] = residue_values(f)
    common = set.intersection(*(set(v) for v in rvs.values()))
    if len(common) < 20:
        return None, f"only {len(common)} residues shared across channels"
    keep = np.array([tuple(k) in common for k in atom_keys])
    if keep.sum() == 0:
        return None, "no atoms match partlist residues"
    _, j = cKDTree(xyz[keep]).query(verts, workers=-1)
    vkey = atom_keys[keep][j]
    out = {}
    for ch, rv in rvs.items():
        out[ch] = np.array([rv[tuple(k)] for k in vkey], dtype=np.float32)
    return out, None


def apbs_potential(pdb, verts, work):
    """Electrostatics at mesh vertices via SURFMAP's own APBS commands."""
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdb, work / "t.pdb")
    np.savetxt(work / "pts.csv", verts, fmt="%.4f", delimiter=",")
    script = (
        "set -e; cd /w; APBSD=/surfmap/APBS; "
        "pdb2pqr30 --ff CHARMM --whitespace t.pdb t.pqr >pqr.log 2>&1; "
        "python3 $APBSD/share/apbs/tools/manip/inputgen.py --method=auto t.pqr >ig.log 2>&1; "
        "sed -i 's|t.pqr|/w/t.pqr|g; s|pot dx pot|pot dx /w/t.pqr|' t.in; "
        "$APBSD/bin/apbs t.in >apbs.log 2>&1; "
        "$APBSD/share/apbs/tools/bin/multivalue pts.csv t.pqr.dx out.mult >mv.log 2>&1; "
        "rm -f t.pqr.dx io.mc")
    r = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "bash",
         "-v", f"{work.as_posix()}:/w", IMAGE, "-lc", script],
        capture_output=True, text=True)
    mult = work / "out.mult"
    if r.returncode != 0 or not mult.exists():
        return None, f"apbs failed: {r.stderr.strip()[:160]}"
    v = np.loadtxt(mult, delimiter=",", usecols=3, dtype=np.float32)
    if len(v) != len(verts):
        return None, f"apbs returned {len(v)} of {len(verts)} values"
    return v, None


# ------------------------------------------------------- neighbour systems ---
def knn_angular(UV, k):
    _, nb = cKDTree(UV).query(UV, k=k + 1, workers=-1)
    return nb[:, 1:]


def knn_geodesic(G, nv, k, radius):
    """k nearest by shortest path across the mesh, bounded by `radius`.

    Any vertex that does not reach k others inside the bound falls back to the
    farthest reached; the bound is set generously so this is rare.
    """
    out = np.empty((nv, k), dtype=np.int32)
    step = max(1, 4000 // max(1, k // 50))
    for lo in range(0, nv, step):
        idx = np.arange(lo, min(lo + step, nv))
        d = dijkstra(G, directed=False, indices=idx, limit=radius)
        d[np.arange(len(idx)), idx] = np.inf
        d[~np.isfinite(d)] = np.inf
        part = np.argpartition(d, min(k, d.shape[1] - 1), axis=1)[:, :k]
        rows = np.arange(len(idx))[:, None]
        order = np.argsort(d[rows, part], axis=1)
        out[idx] = part[rows, order]
    return out


def adjacency(nb, nv):
    rows = np.repeat(np.arange(nv), nb.shape[1])
    A = csr_matrix((np.ones(nb.size), (rows, nb.ravel())), shape=(nv, nv))
    return A.maximum(A.T)


# -------------------------------------------------------------- descriptors --
def morans_i(vals, nb):
    z = vals - vals.mean()
    den = float(np.sum(z ** 2))
    if den <= 0:
        return 0.0
    return float(len(vals) / nb.size * (np.sum(z[:, None] * z[nb]) / den))


def patches(mask, values, A, n):
    idx = np.where(mask)[0]
    if idx.size == 0:
        return 0, 0.0, 0.0, 0.0
    ncomp, lab = connected_components(A[idx][:, idx], directed=False)
    sizes = np.bincount(lab)
    big = int(sizes.argmax())
    return (ncomp, float(sizes[big]) / n,
            float(values[idx][lab == big].mean()), float(idx.size) / n)


def level_patch(f, prefix, ch, v, region, A, n):
    s = SHORT[ch]
    vv = v[region]
    if vv.size < 5:
        return
    if ch == CHARGE:
        for tag, m in (("pos", (v > CHARGE_TAU) & region),
                       ("neg", (v < -CHARGE_TAU) & region)):
            np_, ba, bm, ta = patches(m, v, A, n)
            f[f"{prefix}_{s}_{tag}_npatch"] = np_
            f[f"{prefix}_{s}_{tag}_bigarea"] = ba
            f[f"{prefix}_{s}_{tag}_bigmean"] = bm
            f[f"{prefix}_{s}_{tag}_totarea"] = ta
    else:
        np_, ba, bm, ta = patches((v > 0) & region, v, A, n)
        f[f"{prefix}_{s}_npatch"] = np_
        f[f"{prefix}_{s}_bigarea"] = ba
        f[f"{prefix}_{s}_bigmean"] = bm
        f[f"{prefix}_{s}_totarea"] = ta


def descriptors(maps, cdr, A, nbC, n):
    """Only the geometry-dependent descriptors: patches, Moran's I, cross-channel."""
    f = {}
    whole = np.ones(n, bool)
    cdrm = cdr > CDR_CUTOFF
    for ch in CHEM + [GEOM]:
        v = maps[ch]
        if ch == GEOM:
            q1 = np.percentile(v[whole], 25)
            np_, ba, bm, _ = patches((v < q1) & whole, v, A, n)
            f["wFv_CV_npatch"], f["wFv_CV_bigarea"], f["wFv_CV_bigmean"] = np_, ba, bm
        else:
            level_patch(f, "wFv", ch, v, whole, A, n)
            if cdrm.sum() >= 5:
                level_patch(f, "cdr", ch, v, cdrm, A, n)
    for ch in CHEM + [GEOM]:
        f[f"wFv_{SHORT[ch]}_moran"] = morans_i(maps[ch], nbC)
    for a, b in PAIRS:
        tag = f"{SHORT[a]}_x_{SHORT[b]}"
        A_, B_ = maps[a], maps[b]
        f[f"xch_{tag}_bimoran"] = EF.bimoran(A_, B_, whole, nbC)
        if a == CHARGE:
            hi = B_ > 0
            f[f"xch_{tag}_enr_posHi"] = EF.enr_nbhd(A_ > CHARGE_TAU, hi, whole, nbC)
            f[f"xch_{tag}_enr_negHi"] = EF.enr_nbhd(A_ < -CHARGE_TAU, hi, whole, nbC)
        elif a == GEOM and b in GREASY:
            prot = A_ < np.percentile(A_[whole], 25)
            f[f"xch_{tag}_enr_protHi"] = EF.enr_nbhd(prot, B_ > 0, whole, nbC)
        elif a == GEOM and b == CHARGE:
            prot = A_ < np.percentile(A_[whole], 25)
            f[f"xch_{tag}_enr_protPos"] = EF.enr_nbhd(prot, B_ > CHARGE_TAU, whole, nbC)
            f[f"xch_{tag}_enr_protNeg"] = EF.enr_nbhd(prot, B_ < -CHARGE_TAU, whole, nbC)
    return f


# -------------------------------------------------------------------- run ---
def process(pdb, spacing, work):
    stem = pdb.stem
    xyz, rad, bf, chain = MG.read_pdb(pdb)
    verts, faces = MG.build_surface(xyz, rad, spacing)
    verts, faces = MG.largest_component(verts, faces)
    nv = len(verts)
    G = MG._adj(verts, faces, True)

    atree = cKDTree(xyz)
    _, near = atree.query(verts, workers=-1)
    cdr = bf[near]
    resnb, rchain = read_resids(pdb)
    atom_keys = np.stack([rchain, resnb], axis=1)

    maps, err = transfer_channels(stem, xyz, atom_keys, verts)
    if err:
        return None, err
    elec, err = apbs_potential(pdb, verts, work)
    if err:
        return None, err
    maps[CHARGE] = elec

    cen = xyz.mean(0)
    rv = verts - cen
    UV = rv / np.linalg.norm(rv, axis=1)[:, None]

    k7 = max(3, int(round(K7 * nv / N_PARTICLES_REF)))
    kC = max(20, int(round(K_COLOC * nv / N_PARTICLES_REF)))
    mean_r = float(np.linalg.norm(rv, axis=1).mean())
    radius = float(np.sqrt(kC * (4 * np.pi * mean_r ** 2 / nv) / np.pi)) * 1.8

    nb7_a, nbC_a = knn_angular(UV, k7), knn_angular(UV, kC)
    nb7_g = knn_geodesic(G, nv, k7, radius)
    nbC_g = knn_geodesic(G, nv, kC, radius)

    ang = descriptors(maps, cdr, adjacency(nb7_a, nv), nbC_a, nv)
    geo = descriptors(maps, cdr, adjacency(nb7_g, nv), nbC_g, nv)
    return (stem, nv, k7, kC, ang, geo), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spacing", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th structure")
    ap.add_argument("--out", default=str(HERE / "mesh_comparison" / "descriptor_agreement.csv"))
    ap.add_argument("--work", default=str(Path(os.environ.get("TEMP", "/tmp")) / "mdc_work"))
    a = ap.parse_args()

    pdbs = sorted(ALIGNED.glob("*.pdb"))
    if a.limit:
        pdbs = pdbs[:a.limit]
    si, sn = (int(x) for x in a.shard.split("/"))
    pdbs = pdbs[si::sn]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(a.work)

    rows, ok, bad, t0 = [], 0, 0, time.time()
    print(f"{len(pdbs)} structures | spacing={a.spacing}", flush=True)
    for i, p in enumerate(pdbs, 1):
        try:
            res, err = process(p, a.spacing, work)
        except Exception as e:
            res, err = None, f"{type(e).__name__}: {e}"
        if err:
            bad += 1
            print(f"  [{i}] SKIP {p.stem[:34]}: {err}", flush=True)
            continue
        stem, nv, k7, kC, ang, geo = res
        for key in sorted(set(ang) & set(geo)):
            rows.append((stem, nv, k7, kC, key, ang[key], geo[key]))
        ok += 1
        if i % 10 == 0 or i == len(pdbs):
            print(f"  [{i}/{len(pdbs)}] ok={ok} skip={bad} "
                  f"{time.time()-t0:.0f}s", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["structure", "n_vertices", "k7", "k_coloc",
                    "descriptor", "angular", "geodesic"])
        w.writerows(rows)
    print(f"\n{ok} ok, {bad} skipped, {len(rows)} rows -> {out}")
    print(f"elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
