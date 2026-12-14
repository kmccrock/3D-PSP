"""Patch counts under a minimum patch size, on the mesh and on SURFMAP's particle cloud.

For every structure, channel and region this records the number of connected
components above the threshold, with and without a minimum size, under three
constructions: angular neighbourhoods on the mesh, geodesic neighbourhoods on the
mesh, and the published particle cloud (angular, as the pipeline computes it).
The particle-cloud floor is matched to ten mesh vertices by area.
"""
import argparse, sys
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "feature_generation"))
import mesh_descriptor_compare as M
import mesh_geodesic_compare as MG
import extract_features_3d as EF

RERUN = HERE.parent / "generated_output" / "rerun_fixed"
ALIGNED, SURF, SAP = (RERUN / "work" / "02_aligned", RERUN / "work" / "03_surfmap",
                      RERUN / "work" / "04_surfmap_sap")
MESH_FLOOR = 10


def masks(ch_vals, cdrm, n):
    e, cv = ch_vals["electrostatics"], ch_vals["circular_variance"]
    out = [(c, np.asarray(ch_vals[c], float) > 0) for c in
           ("k_d_hydrophobicity", "stickiness", "SAP")]
    out += [("elec_pos", e > EF.CHARGE_TAU), ("elec_neg", e < -EF.CHARGE_TAU),
            ("CV", cv < np.percentile(cv, 25))]
    res = []
    for name, base in out:
        regions = [(np.ones(n, bool), "wFv")] + ([] if name == "CV" else [(cdrm, "cdr")])
        for reg, rname in regions:
            res.append((name, rname, base & reg))
    return res


def counts(A, mask, floor):
    idx = np.where(mask)[0]
    if idx.size == 0:
        return 0, 0
    nc, lab = connected_components(A[idx][:, idx], directed=False)
    sz = np.bincount(lab)
    return int(nc), int((sz >= floor).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--spacing", type=float, default=0.7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--only", help="file of structure stems, one per line")
    a = ap.parse_args()
    i, nsh = (int(x) for x in a.shard.split("/"))
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    pdbs = sorted(ALIGNED.glob("*.pdb"))
    if a.only:
        keep = set(Path(a.only).read_text().split())
        pdbs = [p for p in pdbs if p.stem in keep]
    pdbs = pdbs[i::nsh]
    out = Path(a.out)
    done = set()
    if out.exists() and out.stat().st_size > 0:
        try:
            done = set(pd.read_csv(out)["structure"].astype(str).unique())
        except Exception:
            done = set()
    print("shard %d: %d structures, %d already done" % (i, len(pdbs), len(done)),
          flush=True)
    ok, skip, nrow = 0, 0, 0
    for j, p in enumerate(pdbs):
        if p.stem in done:
            ok += 1
            continue
        rows = []
        try:
            xyz, rad, bf, chain = MG.read_pdb(p)
            v, f = MG.build_surface(xyz, rad, a.spacing)
            v, f = MG.largest_component(v, f)
            nv = len(v)
            G = MG._adj(v, f, True)
            cen = xyz.mean(0)
            rv = v - cen
            UV = rv / np.linalg.norm(rv, axis=1)[:, None]
            resnb, rchain = M.read_resids(p)
            mp, err = M.transfer_channels(p.stem, xyz, np.stack([rchain, resnb], 1), v)
            if err:
                skip += 1; continue
            elec, err = M.apbs_potential(p, v, work)
            if err:
                skip += 1; continue
            mp[M.CHARGE] = elec
            cdrm = bf[cKDTree(xyz).query(v)[1]] > M.CDR_CUTOFF
            k7 = max(3, int(round(M.K7 * nv / M.N_PARTICLES_REF)))
            kC = max(20, int(round(M.K_COLOC * nv / M.N_PARTICLES_REF)))
            mean_r = float(np.linalg.norm(rv, axis=1).mean())
            radius = float(np.sqrt(kC * (4 * np.pi * mean_r ** 2 / nv) / np.pi)) * 1.8
            Aa = M.adjacency(M.knn_angular(UV, k7), nv)
            Ag = M.adjacency(M.knn_geodesic(G, nv, k7, radius), nv)
            # published particle cloud
            d = EF.load_structure(str(SURF / p.stem), str(SAP / (p.stem + "_sap")))
            Ap, _ = EF.build_graph(d["_UV"])
            npart = len(d["_UV"])
            pfloor = max(1, int(round(MESH_FLOOR * npart / nv)))
            pmask = dict(((c, r), m) for c, r, m in
                         masks({k: d[k] for k in M.CHEM + [M.GEOM]},
                               np.asarray(d["_cdr"], float) > M.CDR_CUTOFF, npart))
            for cname, rname, mask in masks(mp, cdrm, nv):
                ca = counts(Aa, mask, MESH_FLOOR)
                cg = counts(Ag, mask, MESH_FLOOR)
                cp = counts(Ap, pmask[(cname, rname)], pfloor)
                if ca is None or cg is None or cp is None:
                    continue
                rows.append({"structure": p.stem, "channel": cname, "region": rname,
                             "ang_1": ca[0], "ang_f": ca[1], "geo_1": cg[0],
                             "geo_f": cg[1], "pub_1": cp[0], "pub_f": cp[1],
                             "pfloor": pfloor})
            if rows:
                df = pd.DataFrame(rows)
                hdr = not (out.exists() and out.stat().st_size > 0)
                df.to_csv(out, mode="a", header=hdr, index=False)
                nrow += len(df)
            ok += 1
        except Exception as ex:
            skip += 1
            print("  skip %s: %s" % (p.stem[:22], ex), flush=True)
        if j % 10 == 0:
            print("  [%d/%d] ok=%d skip=%d" % (j, len(pdbs), ok, skip), flush=True)
    print("%d ok, %d skipped, %d new rows -> %s" % (ok, skip, nrow, a.out))


if __name__ == "__main__":
    main()
