"""
3D surface-graph feature extraction over the frozen surface-property (3D-PSP) feature set, computed
directly on the raw SURFMAP particle cloud (frame-invariant; no planar projection). Consumes per-channel *partlist.out files
(phi, theta, value, resnb, restype, chain) written by SURFMAP --keep.

Design:
  * Particles from (phi,theta) -> unit vectors on the sphere (frame-invariant embedding).
  * Channels merge per-particle (same surface -> identical particle geometry).
  * Geodesic k-NN graph (cKDTree on unit vectors) for spatial features (patches / Moran / NGTDM).
  * Co-localization is per-particle (representation-agnostic). Distances (dipole / proximity /
    dispersion) are great-circle via intensity-weighted spherical centroids.
  * Regions: whole-Fv (all particles) + CDR (from the bfactor channel = CDR score).
  * Leakage-free per-structure; scale anchors 0 for chemical channels; CV centered at own median.

Usage: python extract_features_3d.py --surfmap_dir <03_surfmap> --sap_dir <04_surfmap_sap> --out <npz>
"""
import argparse
import glob
import os
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

CHEM = ["electrostatics", "k_d_hydrophobicity", "stickiness", "SAP"]
GEOM = "circular_variance"
GREASY = ["k_d_hydrophobicity", "stickiness", "SAP"]
CHARGE = "electrostatics"
SHORT = {"electrostatics": "elec", "k_d_hydrophobicity": "KD", "stickiness": "stick",
         "SAP": "SAP", "circular_variance": "CV"}
CHARGE_TAU = 1.0
CDR_CUTOFF = 0.25
HEAVY = "H"                              # heavy-chain id (ANARCI/IMGT-renumbered); VL = "L"
K = 7                                    # geodesic graph neighbours for patch CONNECTIVITY (sub-residue: ok)
K_COLOC = 300                            # patch-scale neighbourhood (~4 residues @ ~76 particles/residue)
                                         # for ALL spatial-autocorrelation features (single-channel Moran's I
                                         # AND cross-channel bivariate Moran). At k=7 these are sub-residue and
                                         # saturate/collapse; patch scale is where they carry cross-antibody signal.
PAIRS = [("electrostatics", "k_d_hydrophobicity"), ("electrostatics", "SAP"),
         ("electrostatics", "stickiness"), ("circular_variance", "k_d_hydrophobicity"),
         ("circular_variance", "stickiness"), ("circular_variance", "electrostatics")]
# SURFMAP partlist property name for each channel
PROP = {"electrostatics": "electrostatics", "k_d_hydrophobicity": "kyte_doolittle",
        "stickiness": "stickiness", "circular_variance": "circular_variance"}


def _read_partlist(path):
    rows = [l.split() for l in open(path).read().splitlines()[1:] if l.strip()]
    phi = np.array([float(r[0]) for r in rows]); theta = np.array([float(r[1]) for r in rows])
    val = np.array([float(r[2]) for r in rows]); resnb = np.array([int(r[3]) for r in rows])
    chain = np.array([r[5] for r in rows])
    return phi, theta, val, resnb, chain


def load_structure(surfmap_dir, sap_dir):
    """Return dict of per-channel value arrays + geometry, merged per particle."""
    # reference geometry from KD
    kd_f = glob.glob(f"{surfmap_dir}/*kyte_doolittle_partlist.out")[0]
    phi, theta, kd, resnb, chain = _read_partlist(kd_f)
    n = len(phi)
    d = {"k_d_hydrophobicity": kd, "_resnb": resnb, "_chain": chain}
    for ch in ["stickiness", "circular_variance", "electrostatics"]:
        f = glob.glob(f"{surfmap_dir}/*{PROP[ch]}_partlist.out")[0]
        _, _, v, _, _ = _read_partlist(f)
        d[ch] = v if len(v) == n else np.full(n, np.nan)
    # CDR score from bfactor channel
    bf = glob.glob(f"{surfmap_dir}/*bfactor_partlist.out")[0]
    _, _, cdr, _, _ = _read_partlist(bf)
    d["_cdr"] = cdr if len(cdr) == n else np.zeros(n)
    # SAP from the sap surfmap dir (bfactor of the SAP-annotated pdb)
    sap_files = glob.glob(f"{sap_dir}/*bfactor_partlist.out")
    if sap_files:
        _, _, sap, _, _ = _read_partlist(sap_files[0])
        d["SAP"] = sap if len(sap) == n else np.full(n, np.nan)
    else:
        d["SAP"] = np.full(n, np.nan)
    d["_UV"] = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                         np.cos(theta)], axis=1)
    return d


# ── graph + feature helpers ──────────────────────────────────────────────────
def build_graph(UV):
    tree = cKDTree(UV)
    _, nbr = tree.query(UV, k=K + 1)
    nbr = nbr[:, 1:]
    n = len(UV)
    rows = np.repeat(np.arange(n), K); cols = nbr.ravel()
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return A.maximum(A.T), nbr


def morans_i(vals, nbr):
    z = vals - vals.mean()
    num = np.sum(z[:, None] * z[nbr]); W = nbr.size; den = np.sum(z ** 2); n = len(vals)
    return float((n / W) * (num / den)) if den > 0 else 0.0


def patches(mask, values, A, n):
    """-> (n_patches, largest-patch area fraction, largest-patch mean intensity,
           TOTAL supra-threshold area fraction = TAP-PSH/PPC/PNC-style aggregate over ALL patches)."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return 0, 0.0, 0.0, 0.0
    sub = A[idx][:, idx]
    ncomp, lab = connected_components(sub, directed=False)
    sizes = np.bincount(lab); big = int(sizes.argmax())
    return ncomp, float(sizes[big]) / n, float(values[idx][lab == big].mean()), float(len(idx)) / n


def wcentroid(weight, UV, valid):
    w = np.where(valid, np.maximum(weight, 0.0), 0.0)
    if w.sum() <= 1e-9:
        return None
    v = (UV * w[:, None]).sum(0); nv = np.linalg.norm(v)
    return v / nv if nv > 1e-9 else None


def ang_dist(a, b):
    return float(np.arccos(np.clip(np.dot(a, b), -1, 1))) if (a is not None and b is not None) else np.nan


def dispersion(weight, UV, valid):
    w = np.where(valid, np.maximum(weight, 0.0), 0.0)
    if w.sum() <= 1e-9:
        return 0.0
    c = wcentroid(weight, UV, valid)
    if c is None:
        return 0.0
    ang = np.arccos(np.clip(UV @ c, -1, 1))
    return float((w * ang).sum() / w.sum())


def _z(v):
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v, dtype=float)


def bimoran(A_, B_, region, nbr):
    """Symmetric bivariate Moran's I: is high-A located NEAR high-B? Correlate each channel against the
    in-region spatial lag (neighbour-mean) of the other, and average both directions. Neighbourhood-aware
    replacement for a per-particle Pearson — one surface particle is charged OR greasy, rarely both, so a
    same-particle correlation misses a charged patch sitting NEXT TO a hydrophobic patch. Range ~[-1, 1]."""
    if np.count_nonzero(region) < 5:
        return 0.0
    za = _z(A_[region]); zb = _z(B_[region])
    if za.std() < 1e-12 or zb.std() < 1e-12:
        return 0.0
    zA = np.zeros(len(A_)); zA[region] = za
    zB = np.zeros(len(B_)); zB[region] = zb
    cnt = region.astype(float)[nbr].sum(axis=1)                        # in-region neighbours per particle
    lagA = np.divide(zA[nbr].sum(axis=1), cnt, out=np.zeros_like(cnt), where=cnt > 0)
    lagB = np.divide(zB[nbr].sum(axis=1), cnt, out=np.zeros_like(cnt), where=cnt > 0)
    return 0.5 * (float((zA[region] * lagB[region]).mean()) + float((zB[region] * lagA[region]).mean()))


def _nbhd_frac(mask, region, nbr):
    """Fraction of each particle's in-region neighbourhood (self + neighbours) that satisfies mask."""
    m = (mask & region).astype(float); r = region.astype(float)
    hit = m + m[nbr].sum(axis=1); size = r + r[nbr].sum(axis=1)
    return np.divide(hit, size, out=np.zeros_like(size), where=size > 0)


def enr_nbhd(a_mask, b_mask, region, nbr):
    """Neighbourhood-aware co-occurrence enrichment. A particle 'carries' a property if its local
    neighbourhood is enriched for it above the region base-rate; value = observed/expected overlap of the
    two neighbourhood indicators. Registers adjacent patches, not just same-particle coincidence.
    1 = chance. Undefined corners (a marginal absent on the region) return 1.0 (neutral), NOT 0.0 — a 0
    would read to a linear model as 'maximally anti-co-localized' rather than 'motif absent' (matters on
    small regions: CDR posHi corners are 16-24% empty)."""
    n = np.count_nonzero(region)
    if n == 0:
        return 1.0
    ba = np.count_nonzero(a_mask & region) / n; bb = np.count_nonzero(b_mask & region) / n
    if ba <= 0 or bb <= 0:
        return 1.0
    Ah = (_nbhd_frac(a_mask, region, nbr) > ba) & region
    Bh = (_nbhd_frac(b_mask, region, nbr) > bb) & region
    fa = np.count_nonzero(Ah) / n; fb = np.count_nonzero(Bh) / n
    if fa <= 0 or fb <= 0:
        return 1.0
    return float((np.count_nonzero(Ah & Bh) / n) / (fa * fb))


def level_patch(f, prefix, ch, v, region, A, n):
    s = SHORT[ch]; vv = v[region]
    if vv.size < 5:
        return
    f[f"{prefix}_{s}_mean"] = float(vv.mean())
    if ch == CHARGE:
        f[f"{prefix}_{s}_p95"] = float(np.percentile(vv, 95)); f[f"{prefix}_{s}_p05"] = float(np.percentile(vv, 5))
        for tag, m in [("pos", (v > CHARGE_TAU) & region), ("neg", (v < -CHARGE_TAU) & region)]:
            np_, ba, bm, ta = patches(m, v, A, n)
            f[f"{prefix}_{s}_{tag}_npatch"] = np_; f[f"{prefix}_{s}_{tag}_bigarea"] = ba
            f[f"{prefix}_{s}_{tag}_bigmean"] = bm; f[f"{prefix}_{s}_{tag}_totarea"] = ta
    else:
        f[f"{prefix}_{s}_p95"] = float(np.percentile(vv, 95))
        np_, ba, bm, ta = patches((v > 0) & region, v, A, n)
        f[f"{prefix}_{s}_npatch"] = np_; f[f"{prefix}_{s}_bigarea"] = ba
        f[f"{prefix}_{s}_bigmean"] = bm; f[f"{prefix}_{s}_totarea"] = ta


def extract_one(d):
    UV = d["_UV"]; n = len(UV); A, nbr = build_graph(UV)
    _, nbrC = cKDTree(UV).query(UV, k=min(K_COLOC, n - 1) + 1); nbrC = nbrC[:, 1:]   # patch-scale co-loc nbrs
    whole = np.ones(n, bool); cdr = d["_cdr"] > CDR_CUTOFF
    maps = {c: d[c] for c in CHEM + [GEOM]}
    f = {}
    # within-channel: whole (all 5) + CDR (4 chemical)
    for ch in CHEM + [GEOM]:
        v = maps[ch]
        if ch == GEOM:
            vv = v[whole]; f["wFv_CV_mean"] = float(vv.mean()); f["wFv_CV_p05"] = float(np.percentile(vv, 5))
            q1 = np.percentile(vv, 25); np_, ba, bm, _ = patches((v < q1) & whole, v, A, n)   # no CV totarea (=~25% by construction)
            f["wFv_CV_npatch"] = np_; f["wFv_CV_bigarea"] = ba; f["wFv_CV_bigmean"] = bm
        else:
            level_patch(f, "wFv", ch, v, whole, A, n)
            if cdr.sum() >= 5:
                level_patch(f, "cdr", ch, v, cdr, A, n)
    # spatial autocorrelation (whole): single-channel Moran's I at PATCH scale (K_COLOC), not the
    # sub-residue k=7 graph (where it saturates ~ceiling with no cross-antibody spread). NGTDM dropped
    # (near-zero variance across structures at every scale + arbitrary binning; see outline audit 2026-08-09).
    for ch in CHEM + [GEOM]:
        f[f"wFv_{SHORT[ch]}_moran"] = morans_i(maps[ch], nbrC)
    # charge dipole (weighted centroids)
    cp = wcentroid(maps[CHARGE], UV, whole); cn = wcentroid(-maps[CHARGE], UV, whole)
    dd = ang_dist(cp, cn); f["wFv_elec_dipole_angdist"] = dd if np.isfinite(dd) else 0.0
    # cross-channel (whole): patch-scale bivariate-Moran + sign-aware neighbourhood enrichment
    for a, b in PAIRS:
        sa, sb = SHORT[a], SHORT[b]; tag = f"{sa}_x_{sb}"; A_, B_ = maps[a], maps[b]
        f[f"xch_{tag}_bimoran"] = bimoran(A_, B_, whole, nbrC)
        if a == CHARGE:
            hi = B_ > 0
            f[f"xch_{tag}_enr_posHi"] = enr_nbhd(A_ > CHARGE_TAU, hi, whole, nbrC)
            f[f"xch_{tag}_enr_negHi"] = enr_nbhd(A_ < -CHARGE_TAU, hi, whole, nbrC)
        elif a == GEOM and b in GREASY:
            prot = A_ < np.percentile(A_[whole], 25)
            f[f"xch_{tag}_enr_protHi"] = enr_nbhd(prot, B_ > 0, whole, nbrC)
        elif a == GEOM and b == CHARGE:
            prot = A_ < np.percentile(A_[whole], 25)
            f[f"xch_{tag}_enr_protPos"] = enr_nbhd(prot, B_ > CHARGE_TAU, whole, nbrC)
            f[f"xch_{tag}_enr_protNeg"] = enr_nbhd(prot, B_ < -CHARGE_TAU, whole, nbrC)
    # CDR cross-channel (charge x greasy): patch-scale bivariate-Moran + enrichment
    if cdr.sum() >= 5:
        f["cdr_CV_mean"] = float(maps[GEOM][cdr].mean())
        for g in GREASY:
            tg = f"elec_x_{SHORT[g]}"
            f[f"cdrx_{tg}_bimoran"] = bimoran(maps[CHARGE], maps[g], cdr, nbrC)
            f[f"cdrx_{tg}_enr_posHi"] = enr_nbhd(maps[CHARGE] > CHARGE_TAU, maps[g] > 0, cdr, nbrC)
        # VH-CDR charge x hydrophobicity co-localization -- Chen 2024: polyreactivity is primarily
        # HEAVY-chain-CDR driven. Exploratory (__cand): exact operationalization of that hypothesis, but
        # small region -> the posHi corner is fragile. Whole-CDR versions above remain the robust form.
        vh = cdr & (d["_chain"] == HEAVY); okvh = vh.sum() >= 5
        f["cdrx_VH_elec_x_KD_bimoran__cand"] = bimoran(maps[CHARGE], maps["k_d_hydrophobicity"], vh, nbrC) if okvh else 0.0
        f["cdrx_VH_elec_x_KD_enr_posHi__cand"] = enr_nbhd(maps[CHARGE] > CHARGE_TAU, maps["k_d_hydrophobicity"] > 0, vh, nbrC) if okvh else 0.0
    # proximity (Tier-C): weighted-centroid geodesic distance
    for sign, cw in [("pos", maps[CHARGE]), ("neg", -maps[CHARGE])]:
        cA = wcentroid(cw, UV, whole)
        for g in GREASY:
            cB = wcentroid(maps[g], UV, whole)
            dd = ang_dist(cA, cB); f[f"prox_{sign}Elec_{SHORT[g]}__cand"] = dd if np.isfinite(dd) else 0.0
    # dispersion (Tier-C)
    f["wFv_elec_pos_disp__cand"] = dispersion(maps[CHARGE], UV, whole)
    f["wFv_elec_neg_disp__cand"] = dispersion(-maps[CHARGE], UV, whole)
    for g in GREASY:
        f[f"wFv_{SHORT[g]}_disp__cand"] = dispersion(maps[g], UV, whole)
    med = np.median(maps[GEOM][whole]); f["wFv_CV_disp__cand"] = dispersion(med - maps[GEOM], UV, whole)
    return f


def _d_from_record(p):
    """Build the extract_one input dict from a consolidated surface_particles_3d.npz record."""
    chans = ["electrostatics", "k_d_hydrophobicity", "stickiness", "SAP", "circular_variance"]
    V = np.asarray(p["V"], float)
    d = {"_UV": np.asarray(p["UV"], float), "_cdr": np.asarray(p["cdr"], float),
         "_resnb": p["resnb"], "_chain": np.asarray(p["chain"])}
    for i, c in enumerate(chans):
        d[c] = V[:, i]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surfmap_root", help="03_surfmap dir (per-structure subdirs)")
    ap.add_argument("--sap_root", help="04_surfmap_sap dir")
    ap.add_argument("--particles_npz", help="consolidated surface_particles_3d.npz (fast path; no SURFMAP)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []; names = None; ids = []
    if args.particles_npz:                                   # fast path: recompute from saved particles
        dd = np.load(args.particles_npz, allow_pickle=True)
        for pid, p in zip(list(dd["ids"]), dd["particles"]):
            try:
                feats = extract_one(_d_from_record(p))
            except Exception as e:
                print(f"  SKIP {pid}: {e}"); continue
            if names is None:
                names = list(feats.keys())
            rows.append([feats.get(k, np.nan) for k in names]); ids.append(pid)
        M = np.array(rows, float)
        np.savez_compressed(args.out, X=M, feature_names=np.array(names), ids=np.array(ids, dtype=object))
        print(f"Wrote {args.out}: {M.shape[0]} structures x {M.shape[1]} features "
              f"(any NaN? {bool(np.isnan(M).any())})")
        return
    struct_dirs = sorted(d for d in glob.glob(f"{args.surfmap_root}/*") if os.path.isdir(d))
    for sd in struct_dirs:
        stem = os.path.basename(sd)
        if not glob.glob(f"{sd}/*kyte_doolittle_partlist.out"):
            continue
        sap_dir = f"{args.sap_root}/{stem}_sap"   # SURFMAP-SAP output dir has a _sap suffix
        try:
            d = load_structure(sd, sap_dir)
            feats = extract_one(d)
        except Exception as e:
            print(f"  SKIP {stem}: {e}"); continue
        if names is None:
            names = list(feats.keys())
        rows.append([feats.get(k, np.nan) for k in names])
        ids.append(stem.split("_imgt")[0])
    M = np.array(rows, float)
    np.savez_compressed(args.out, X=M, feature_names=np.array(names), ids=np.array(ids, dtype=object))
    print(f"Wrote {args.out}: {M.shape[0]} structures x {M.shape[1]} features "
          f"(any NaN? {bool(np.isnan(M).any())})")


if __name__ == "__main__":
    main()
