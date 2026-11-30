"""Uncertainty on the CV -> GDPa3 degradation contrast (JPS Reviewer #1; supports claim D1).

D1 as elevated claims that 3D-PSP descriptors PORT to a new cohort better than the established
descriptor panel. The statistic behind that claim is a difference of differences:

    drop(block)      = rho_GDPa3(block) - rho_CV(block)            (negative = degradation)
    contrast(block)  = drop(3D-PSP) - drop(reference block)        (positive = 3D-PSP ports better)

Table 3 reports the two rho's per block but no interval on either drop, and the only interval in
the paper that touches this -- HIC single-block on GDPa3 -- conditions the CV side away entirely.
The panel-level support is a Wilcoxon over five endpoints (n=5). This script supplies the missing
per-endpoint uncertainty.

TWO COHORTS, BOTH RESAMPLED. rho_CV is estimated on the 242 GDPa1 antibodies and rho_GDPa3 on the
~80 GDPa3 antibodies. They are disjoint sets of molecules, so a draw resamples each independently
and recomputes the whole contrast. Resampling only GDPa3 (the cheaper thing to do, and what the
existing HIC interval does) understates the uncertainty because it treats rho_CV as known.

PAIRED ACROSS BLOCKS. Within a draw every block is scored on the SAME resampled antibodies, so the
correlations move together and only their difference is resampled. This is the same logic as
increment_ci.py, applied to a contrast of drops rather than to a single Delta-rho.

COHORT-LEVEL RESAMPLING. The sampling unit is an antibody, not an (antibody, endpoint) pair, so a
draw resamples the cohort once and then restricts to the antibodies labelled for each endpoint.
Draw-to-draw n therefore varies slightly, and the five endpoints share a resample -- which is what
makes the panel-mean interval at the bottom honest about the shared cohort.

GDPa1 side is fold-stratified (primary, conditions on the shipped fold design); --plain switches
it to unstratified for sensitivity. GDPa3 has no folds, so it is always plain.

Predictions are fixed before any resampling: this is test-sampling variance conditional on the
fitted models, the same basis as Table 3.

Usage:  python portability_ci.py [--n-boot 2000] [--quick]
Output: results/portability_ci.csv, results/portability_ci_panel.csv
"""
import os
from pathlib import Path
import argparse
import warnings

import numpy as np
import pandas as pd

import mb

warnings.filterwarnings("ignore")
OUT = Path(os.environ.get("RESULTS_DIR", str(mb.D3 / "model_building" / "results")))
OUT.mkdir(parents=True, exist_ok=True)

FULL_MKW = dict(kind="cv", cv=5, n_alphas=50, seed=0)   # published settings
BLOCKS = ["3D-PSP", "MOE", "AbLang2"]
REFS = ["MOE", "AbLang2"]


def fit_all(D):
    """OOF predictions on GDPa1 and held-out predictions on GDPa3, per endpoint per block."""
    P = {}
    for ep in mb.TARGETS:
        ytr = D["y_tr"][ep].dropna()
        trn = [n for n in D["tr_names"] if n in ytr.index]
        yte = D["y_te"][ep].dropna()
        ten = [n for n in D["te_names"] if n in yte.index]
        rec = {"trn": trn, "ten": ten, "ytr": ytr.loc[trn], "yte": yte.loc[ten], "oof": {}, "test": {}}
        for b in BLOCKS:
            folds = D["folds"].loc[trn]
            rec["oof"][b] = mb.cv_oof(mb.assemble(D["blocks_tr"], trn, b), rec["ytr"], folds, FULL_MKW)
            m = mb.make_model(**FULL_MKW)
            m.fit(mb.assemble(D["blocks_tr"], trn, b).values, rec["ytr"].values)
            rec["test"][b] = pd.Series(m.predict(mb.assemble(D["blocks_te"], ten, b).values), index=ten)
        P[ep] = rec
        print("  fitted %-14s n_cv=%4d n_gdpa3=%3d" % (ep, len(trn), len(ten)))
    return P


def draw_indices(cohort, rng, folds=None):
    """Resample positions within `cohort` (a list of names). Fold-stratified if folds given."""
    if folds is None:
        return rng.integers(0, len(cohort), len(cohort))
    pos = {n: i for i, n in enumerate(cohort)}
    out = []
    for f in sorted(folds.unique()):
        ix = np.array([pos[n] for n in folds[folds == f].index])
        out.append(rng.choice(ix, size=len(ix), replace=True))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--plain", action="store_true", help="unstratified GDPa1 resampling (sensitivity)")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n_boot = 200

    D = mb.load_data()                                   # default = isotype-stratified folds
    print("fitting %d blocks x %d endpoints (%d GDPa1 / %d GDPa3)"
          % (len(BLOCKS), len(mb.TARGETS), len(D["tr_names"]), len(D["te_names"])))
    P = fit_all(D)

    # anti-drift: the point estimates must reproduce the two published tables
    cv_pub = pd.read_csv(OUT / "descriptive_full_isotype.csv").set_index("endpoint")
    g3_pub = pd.read_csv(OUT / "descriptive_gdpa3.csv").set_index("endpoint")
    print("\npoint estimates vs published tables (CV / GDPa3):")
    point = {}
    for ep in mb.TARGETS:
        r = P[ep]
        point[ep] = {}
        for b in BLOCKS:
            rcv = mb._rho(r["ytr"].values, r["oof"][b].values)
            rg3 = mb._rho(r["yte"].values, r["test"][b].values)
            point[ep][b] = {"cv": rcv, "g3": rg3, "drop": rg3 - rcv}
            ok = (abs(rcv - cv_pub.loc[ep, b]) < 1e-3) and (abs(rg3 - g3_pub.loc[ep, b]) < 1e-3)
            print("  %-14s %-8s cv %+.3f (pub %+.3f)   gdpa3 %+.3f (pub %+.3f)   %s"
                  % (ep, b, rcv, cv_pub.loc[ep, b], rg3, g3_pub.loc[ep, b],
                     "MATCH" if ok else "** MISMATCH **"))

    # bootstrap: one draw = one resample of each cohort, shared by all endpoints and all blocks
    rng = np.random.default_rng(0)
    nb = a.n_boot
    drops = {ep: {b: np.full(nb, np.nan) for b in BLOCKS} for ep in mb.TARGETS}
    # sensitivity: which cohort carries the uncertainty
    drops_g3only = {ep: {b: np.full(nb, np.nan) for b in BLOCKS} for ep in mb.TARGETS}
    drops_cvonly = {ep: {b: np.full(nb, np.nan) for b in BLOCKS} for ep in mb.TARGETS}

    tr_all, te_all = D["tr_names"], D["te_names"]
    folds_all = None if a.plain else D["folds"].loc[tr_all]

    for i in range(nb):
        itr = draw_indices(tr_all, rng, folds_all)
        ite = draw_indices(te_all, rng)
        for ep in mb.TARGETS:
            r = P[ep]
            # restrict each resample to antibodies labelled for this endpoint
            lab_tr, lab_te = set(r["trn"]), set(r["ten"])
            sel_tr = [tr_all[j] for j in itr if tr_all[j] in lab_tr]
            sel_te = [te_all[j] for j in ite if te_all[j] in lab_te]
            ycv, yg3 = r["ytr"].loc[sel_tr].values, r["yte"].loc[sel_te].values
            for b in BLOCKS:
                pcv = r["oof"][b].loc[sel_tr].values
                pg3 = r["test"][b].loc[sel_te].values
                rcv_d, rg3_d = mb._rho(ycv, pcv), mb._rho(yg3, pg3)
                drops[ep][b][i] = rg3_d - rcv_d
                drops_g3only[ep][b][i] = rg3_d - point[ep][b]["cv"]
                drops_cvonly[ep][b][i] = point[ep][b]["g3"] - rcv_d

    def ci(d):
        d = d[~np.isnan(d)]
        return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    rows = []
    print("\n" + "=" * 100)
    print("DROP = rho_GDPa3 - rho_CV   (negative = degrades)")
    print("=" * 100)
    for ep in mb.TARGETS:
        print("\n=== %s  (n_cv=%d, n_gdpa3=%d) ===" % (ep, len(P[ep]["trn"]), len(P[ep]["ten"])))
        for b in BLOCKS:
            lo, hi = ci(drops[ep][b])
            print("  drop %-8s %+.3f  95%% CI [%+.3f, %+.3f]" % (b, point[ep][b]["drop"], lo, hi))
        for ref in REFS:
            c = drops[ep]["3D-PSP"] - drops[ep][ref]
            lo, hi = ci(c)
            pt = point[ep]["3D-PSP"]["drop"] - point[ep][ref]["drop"]
            pgt = float(np.nanmean(c > 0))
            lo_g3, hi_g3 = ci(drops_g3only[ep]["3D-PSP"] - drops_g3only[ep][ref])
            lo_cv, hi_cv = ci(drops_cvonly[ep]["3D-PSP"] - drops_cvonly[ep][ref])
            print("  CONTRAST vs %-8s %+.3f  95%% CI [%+.3f, %+.3f]  P(>0)=%.3f  %s"
                  % (ref, pt, lo, hi, pgt, "spans 0" if lo <= 0 <= hi else "EXCLUDES 0"))
            print("      (GDPa3-only resample [%+.3f, %+.3f]   GDPa1-only resample [%+.3f, %+.3f])"
                  % (lo_g3, hi_g3, lo_cv, hi_cv))
            rows.append({
                "endpoint": ep, "reference": ref,
                "n_cv": len(P[ep]["trn"]), "n_gdpa3": len(P[ep]["ten"]),
                "rho_cv_3d": round(point[ep]["3D-PSP"]["cv"], 4),
                "rho_gdpa3_3d": round(point[ep]["3D-PSP"]["g3"], 4),
                "drop_3d": round(point[ep]["3D-PSP"]["drop"], 4),
                "rho_cv_ref": round(point[ep][ref]["cv"], 4),
                "rho_gdpa3_ref": round(point[ep][ref]["g3"], 4),
                "drop_ref": round(point[ep][ref]["drop"], 4),
                "contrast": round(pt, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                "p_gt0": round(pgt, 4), "spans_zero": bool(lo <= 0 <= hi),
                "ci_lo_gdpa3only": round(lo_g3, 4), "ci_hi_gdpa3only": round(hi_g3, 4),
                "ci_lo_gdpa1only": round(lo_cv, 4), "ci_hi_gdpa1only": round(hi_cv, 4),
            })

    pd.DataFrame(rows).to_csv(OUT / "portability_ci.csv", index=False)

    # panel level: mean contrast across the five endpoints, per draw
    print("\n" + "=" * 100)
    print("PANEL LEVEL (mean contrast over the 5 endpoints; endpoints share each cohort resample)")
    print("=" * 100)
    prows = []
    for ref in REFS:
        C = np.vstack([drops[ep]["3D-PSP"] - drops[ep][ref] for ep in mb.TARGETS])   # 5 x nb
        mean_draw = np.nanmean(C, axis=0)
        wins_draw = np.nansum(C > 0, axis=0)
        lo, hi = ci(mean_draw)
        pt = float(np.mean([point[ep]["3D-PSP"]["drop"] - point[ep][ref]["drop"] for ep in mb.TARGETS]))
        print("\n  vs %s:  mean contrast %+.3f  95%% CI [%+.3f, %+.3f]  P(mean>0)=%.3f"
              % (ref, pt, lo, hi, np.nanmean(mean_draw > 0)))
        print("      endpoints won (of 5): median %.0f, P(>=3)=%.3f, P(=5)=%.3f"
              % (np.median(wins_draw), np.mean(wins_draw >= 3), np.mean(wins_draw == 5)))
        prows.append({"reference": ref, "mean_contrast": round(pt, 4),
                      "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                      "p_mean_gt0": round(float(np.nanmean(mean_draw > 0)), 4),
                      "median_wins": float(np.median(wins_draw)),
                      "p_wins_ge3": round(float(np.mean(wins_draw >= 3)), 4),
                      "p_wins_eq5": round(float(np.mean(wins_draw == 5)), 4),
                      "n_boot": nb, "gdpa1_scheme": "plain" if a.plain else "fold-stratified"})

    # mean drop per block, for the three-way ordering in the text
    print("\n  mean drop across endpoints (negative = degrades):")
    for b in BLOCKS:
        M = np.vstack([drops[ep][b] for ep in mb.TARGETS])
        md = np.nanmean(M, axis=0)
        lo, hi = ci(md)
        pt = float(np.mean([point[ep][b]["drop"] for ep in mb.TARGETS]))
        print("    %-8s %+.3f  95%% CI [%+.3f, %+.3f]" % (b, pt, lo, hi))
        prows.append({"reference": "mean_drop_" + b, "mean_contrast": round(pt, 4),
                      "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                      "n_boot": nb, "gdpa1_scheme": "plain" if a.plain else "fold-stratified"})

    pd.DataFrame(prows).to_csv(OUT / "portability_ci_panel.csv", index=False)
    print("\nwrote %s" % (OUT / "portability_ci.csv"))
    print("wrote %s" % (OUT / "portability_ci_panel.csv"))


if __name__ == "__main__":
    main()
