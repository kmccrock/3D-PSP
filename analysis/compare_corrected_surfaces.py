# -*- coding: utf-8 -*-
"""Quantify what the SURFMAP particle-numbering patch changes.

Compares the published feature matrix against the one produced by the patched,
version-pinned image, and reports:

  * how many structures changed at all, split by cohort;
  * how many of the 97 frozen descriptors moved, and by how much;
  * which descriptor families are most affected;
  * the 67 structures predicted to be affected (>= 11,000 particles) against
    the structures that actually changed, as a check on the mechanism.

Usage:
  python compare_corrected_surfaces.py --old <published.npz> --new <rerun.npz> \
      [--particles <surface_particles_3d.npz>]
"""
import argparse

import numpy as np


def load(path):
    d = np.load(path, allow_pickle=True)
    names = [str(n) for n in d["feature_names"]]
    ids = [str(i) for i in d["ids"]]
    return d["X"], names, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--particles")
    ap.add_argument("--frozen", default="feature_generation/frozen_feature_list_3d.txt")
    a = ap.parse_args()

    Xo, no, io_ = load(a.old)
    Xn, nn, in_ = load(a.new)

    if no != nn or io_ != in_:
        common_f = [f for f in no if f in set(nn)]
        common_i = [i for i in io_ if i in set(in_)]
        print("NOTE: realigning on %d shared descriptors and %d shared structures"
              % (len(common_f), len(common_i)))
        fo = {f: k for k, f in enumerate(no)}
        fn = {f: k for k, f in enumerate(nn)}
        so = {i: k for k, i in enumerate(io_)}
        sn = {i: k for k, i in enumerate(in_)}
        Xo = Xo[np.ix_([so[i] for i in common_i], [fo[f] for f in common_f])]
        Xn = Xn[np.ix_([sn[i] for i in common_i], [fn[f] for f in common_f])]
        names, ids = common_f, common_i
    else:
        names, ids = no, io_

    ids = np.array(ids)
    g3 = np.array([i.startswith("P907-") for i in ids])
    d = Xn - Xo
    rowchg = np.abs(d).max(axis=1) > 0

    print("\n=== structures ===")
    print("compared              : %d (%d GDPa1, %d GDPa3)"
          % (len(ids), (~g3).sum(), g3.sum()))
    print("changed by the patch  : %d (%d GDPa1, %d GDPa3)"
          % (rowchg.sum(), (rowchg & ~g3).sum(), (rowchg & g3).sum()))

    if a.particles:
        z = np.load(a.particles, allow_pickle=True)
        pid = [str(i) for i in z["ids"]]
        cnt = {pid[k]: len(p.item()["UV"]) if hasattr(p, "item") else len(p["UV"])
               for k, p in enumerate(z["particles"])}
        pred = np.array([cnt.get(i, 0) >= 11000 for i in ids])
        print("\n=== mechanism check (>= 11,000 particles should be the affected set) ===")
        print("predicted affected    : %d" % pred.sum())
        print("predicted and changed : %d" % (pred & rowchg).sum())
        print("changed but not pred. : %d" % (rowchg & ~pred).sum())
        print("predicted but unchanged: %d" % (pred & ~rowchg).sum())

    print("\n=== descriptors ===")
    colchg = np.abs(d).max(axis=0) > 0
    print("descriptors that moved: %d of %d" % (colchg.sum(), len(names)))

    denom = np.where(np.abs(Xo) > 0, np.abs(Xo), np.nan)
    rel = np.abs(d) / denom
    worst = np.nanmax(rel, axis=0)
    order = np.argsort(-np.nan_to_num(worst))
    print("\nlargest relative change per descriptor (top 15):")
    for k in order[:15]:
        if not colchg[k]:
            continue
        nz = np.abs(d[:, k]) > 0
        print("  %-34s changed in %3d structures, max rel %.3f, max abs %.4g"
              % (names[k][:34], nz.sum(), np.nan_to_num(worst[k]), np.abs(d[:, k]).max()))

    fam = {}
    for k, nm in enumerate(names):
        if not colchg[k]:
            continue
        key = ("npatch" if "npatch" in nm else
               "patch area/intensity" if any(t in nm for t in ("bigarea", "totarea", "bigmean")) else
               "dispersion/proximity" if ("disp" in nm or nm.startswith("prox")) else
               "Moran / co-localization" if ("moran" in nm or "_x_" in nm or "enr" in nm) else
               "level (mean / percentile)" if any(t in nm for t in ("mean", "_p95", "_p05")) else
               "other")
        fam[key] = fam.get(key, 0) + 1
    print("\naffected descriptors by family:")
    for k, v in sorted(fam.items(), key=lambda x: -x[1]):
        print("  %-28s %d" % (k, v))


if __name__ == "__main__":
    main()
