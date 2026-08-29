"""
3D-PSP feature redundancy + rotation-robustness analysis (correlation-prune decision support).

Runs on GDPa1 (training) ONLY for the correlation prune (leakage-safe). Uses both
orientations to report rotation robustness.

Reports:
  A. Highly-correlated feature pairs (|r|>THRESH) on GDPa1 -> prune candidates.
  B. whole-Fv vs CDR correlation for every feature that has both versions
     (answers: "are Fv and CDR level/patch highly correlated?").
  C. Rotation robustness: corr(90deg, 0deg) per feature across structures; grouped
     (level/patch ~invariant vs Moran/dipole position-dependent; geodesic proximity).

Usage (container, both feature npz mounted under /data):
  python feature_prune.py --f90 /data/out_90deg/features_3d.npz \
                          --f0 /data/out_0deg/features_3d.npz
"""
import argparse
import numpy as np
import pandas as pd

THRESH = 0.90


def load(path):
    d = np.load(path, allow_pickle=True)
    return pd.DataFrame(d["X"], columns=[str(n) for n in d["feature_names"]],
                        index=[str(i) for i in d["ids"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f90", required=True)
    ap.add_argument("--f0", required=True)
    args = ap.parse_args()

    df90 = load(args.f90); df0 = load(args.f0)
    is_gdpa1 = ~df90.index.str.startswith("P907-")
    g1 = df90[is_gdpa1]
    print(f"Features: {df90.shape[1]}   GDPa1 (training): {is_gdpa1.sum()}   held-out: {(~is_gdpa1).sum()}\n")

    # ---- A. highly-correlated pairs on GDPa1 ----
    C = g1.corr()                                          # pairwise-complete
    cols = list(C.columns)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = C.iloc[i, j]
            if np.isfinite(r) and abs(r) >= THRESH:
                pairs.append((abs(r), cols[i], cols[j]))
    pairs.sort(reverse=True)
    print(f"=== A. Feature pairs with |r| >= {THRESH} on GDPa1: {len(pairs)} ===")
    for r, a, b in pairs[:40]:
        print(f"  {r:.3f}  {a:35s} ~ {b}")
    inhi = set()
    for _, a, b in pairs:
        inhi.add(a); inhi.add(b)
    print(f"  features involved in >=1 high-corr pair: {len(inhi)}/{len(cols)}")

    # ---- B. whole-Fv vs CDR ----
    print("\n=== B. whole-Fv vs CDR correlation (matching features) ===")
    wcdr = []
    for c in cols:
        if c.startswith("cdr_"):
            w = "wFv_" + c[len("cdr_"):]
            if w in C.columns:
                r = g1[[w, c]].corr().iloc[0, 1]
                wcdr.append((r, w, c))
    for r, w, c in sorted(wcdr, key=lambda t: -abs(t[0])):
        print(f"  r={r:+.3f}  {w:32s} ~ {c}")
    if wcdr:
        arr = np.array([abs(r) for r, _, _ in wcdr])
        print(f"  median |r| whole~CDR = {np.median(arr):.3f}  ({(arr>=THRESH).sum()}/{len(arr)} at |r|>={THRESH})")

    # ---- C. rotation robustness ----
    print("\n=== C. rotation robustness: corr(90deg, 0deg) across structures (all 324) ===")
    common = [c for c in df90.columns if c in df0.columns]
    rot = {}
    for c in common:
        a = df90[c].values; b = df0[c].values
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() > 10 and np.std(a[m]) > 1e-9 and np.std(b[m]) > 1e-9:
            rot[c] = np.corrcoef(a[m], b[m])[0, 1]
    rr = pd.Series(rot)

    def grp(pred):
        s = rr[[c for c in rr.index if pred(c)]]
        return f"n={len(s):3d}  median r={s.median():+.3f}  min={s.min():+.3f}" if len(s) else "n=0"
    print(f"  level/patch (mean/p95/npatch/areafrac/bigmean): {grp(lambda c: any(k in c for k in ['_mean','_p95','_p05','npatch','areafrac','bigmean']))}")
    print(f"  Moran's I (position-dependent):                 {grp(lambda c: 'moran' in c)}")
    print(f"  dipole (position-dependent):                    {grp(lambda c: 'dipole' in c)}")
    print(f"  cross-channel xcov/pearson/enrich:              {grp(lambda c: c.startswith('xch_') or c.startswith('cdrx_'))}")
    print(f"  GEODESIC patch proximity (__cand):              {grp(lambda c: c.startswith('prox_'))}")
    print(f"  NGTDM coarseness (__cand):                      {grp(lambda c: 'ngtdm' in c)}")
    print(f"  ALL features:                                   {grp(lambda c: True)}")
    print("\n  least rotation-robust 10:")
    for c, r in rr.sort_values().head(10).items():
        print(f"    {r:+.3f}  {c}")


if __name__ == "__main__":
    main()
