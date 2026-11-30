"""
CLI runner for the 3D-PSP modeling methods (model_building/modeling_methods.md).

  python run_modeling.py smoke                 # fast end-to-end validation (tiny settings, 1 endpoint)
  python run_modeling.py missingness           # [R4] per-endpoint n + missingness structure
  python run_modeling.py increment [--full]    # Q1: paired CV Delta-rho + permutation p, all endpoints
  python run_modeling.py stability  [--full]   # Q2: stability selection (union + MOE+3D) with shuffle ceiling
  python run_modeling.py gdpa3      [--full]   # external GDPa3 paired-bootstrap CIs
  python run_modeling.py all --full            # the real run (writes results/)

--full uses the pre-registered settings (1000 perms/boots, 200 subsamples, LassoCV inner lambda).
Default (no --full) uses fast settings for a quick check. Nothing here changes the frozen features/plan.
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
warnings.filterwarnings("ignore")

import mb

# Results go to results/ by default. Set RESULTS_DIR to write elsewhere, so a
# rerun (e.g. on surfaces from the SURFMAP-patched image) cannot overwrite the
# result files the published numbers were read from.
OUT = Path(os.environ.get(
    "RESULTS_DIR", str(Path(__file__).resolve().parent / "results")))
OUT.mkdir(parents=True, exist_ok=True)
print(f"[run_modeling] results dir: {OUT}", flush=True)


def _settings(full):
    if full:
        return dict(kind="cv", cv=5, n_alphas=50, n_perm=1000, n_sub=200,
                    ceil_perm=50, ceil_sub=100, n_boot=1000)
    return dict(kind="cv", cv=3, n_alphas=15, n_perm=50, n_sub=40,
                ceil_perm=12, ceil_sub=30, n_boot=200)


def _mkw(s, seed=0):
    return dict(kind=s["kind"], cv=s["cv"], n_alphas=s["n_alphas"], seed=seed)


def cmd_missingness(D, s, endpoints, tag):
    rep = mb.missingness_report(D["blocks_tr"], D["tr_names"], D["y_tr"])
    print("\n[R4] Missingness (AUC~0.5 => missingness unrelated to features; >0.65 => structured/MNAR risk):")
    print(rep.to_string(index=False))
    rep.to_csv(OUT / f"missingness_{tag}.csv", index=False)
    return rep


def cmd_increment(D, s, endpoints, tag):
    mkw = _mkw(s)
    rows = []
    for t in endpoints:
        y = D["y_tr"][t].dropna()
        names = [n for n in D["tr_names"] if n in y.index]
        folds = D["folds"].loc[names]
        inc = mb.increment(D["blocks_tr"], names, y.loc[names], folds, mkw)
        perm = mb.perm_increment(D["blocks_tr"], names, y.loc[names], folds, mkw, n_perm=s["n_perm"])
        # per-fold delta = per-fold(full) - per-fold(base): shows if the pooled increment rides on 1-2 folds
        pf_delta = [round(f - b, 3) for f, b in zip(inc["rho_full"]["perfold"], inc["rho_base"]["perfold"])]
        r = {"endpoint": t, "n": len(names),
             "rho_base": round(inc["rho_base"]["pooled"], 4),
             "rho_full": round(inc["rho_full"]["pooled"], 4),
             "delta": round(inc["delta_pooled"], 4),
             "p_perm": round(perm["p_perm"], 4),
             "delta_perfold": ";".join(f"{d:+.3f}" for d in pf_delta),
             "rho_full_perfold_mean": round(inc["rho_full"]["perfold_mean"], 4),
             "rho_full_perfold_sd": round(inc["rho_full"]["perfold_sd"], 4),
             "rho_full_fold_centered": round(inc["rho_full"]["fold_centered"], 4),
             "pooled_vs_perfold_gap": round(inc["rho_full"]["pooled"] - inc["rho_full"]["perfold_mean"], 4)}
        rows.append(r)
        print(f"  {t:14s} n={r['n']:3d}  base={r['rho_base']:+.3f}  full={r['rho_full']:+.3f}  "
              f"Δ={r['delta']:+.3f}  p={r['p_perm']:.3f}  [pooled−perfold={r['pooled_vs_perfold_gap']:+.3f}]")
    df = pd.DataFrame(rows)
    # Holm-Bonferroni (FWER) across ALL five endpoints (tested symmetrically). Holm is dependence-robust
    # and the natural choice for a small number of endpoints; used as the single reported adjustment.
    p = df["p_perm"].values.astype(float)
    m = len(p); order = np.argsort(p)
    holm = np.empty(m); run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx]); holm[idx] = min(run, 1.0)
    df["p_holm"] = np.round(holm, 4)
    print("\n  Holm-adjusted multiplicity across all 5 endpoints:")
    print(df[["endpoint", "p_perm", "p_holm"]].to_string(index=False))
    df.to_csv(OUT / f"increment_{tag}.csv", index=False)
    return df


def cmd_stability(D, s, endpoints, tag):
    mkw = _mkw(s)
    allrows = []
    for t in endpoints:
        y = D["y_tr"][t].dropna()
        names = [n for n in D["tr_names"] if n in y.index]
        for set_key in ["MOE+3D", mb.FULL]:
            X = mb.assemble(D["blocks_tr"], names, set_key)
            freq = mb.stability(X, y.loc[names], names, mkw, n_sub=s["n_sub"])
            ceil = mb.stability_ceiling(D["blocks_tr"], names, y.loc[names], mkw, set_key,
                                        n_perm=s["ceil_perm"], n_sub=s["ceil_sub"])
            is3d = freq.index.isin(D["blocks_tr"]["3D"].columns)
            top3d = freq[is3d].sort_values(ascending=False)
            surv = top3d[top3d > ceil["ceiling_q95"]]
            print(f"  {t:14s} [{set_key:16s}] ceiling(q95)={ceil['ceiling_q95']:.2f}  "
                  f"3D>ceiling: {len(surv)}  top: {list(surv.index[:4])}")
            for feat, fr in top3d.items():
                allrows.append({"endpoint": t, "model": set_key, "feature": feat,
                                "sel_freq": round(float(fr), 3),
                                "ceiling_q95": round(ceil["ceiling_q95"], 3),
                                "above_ceiling": bool(fr > ceil["ceiling_q95"])})
    pd.DataFrame(allrows).to_csv(OUT / f"stability_{tag}.csv", index=False)
    return allrows


def cmd_descriptive(D, s, endpoints, tag):
    """Descriptive-only [R]: standalone 5-fold CV pooled rho for every feature set (the extra sets). Not
    part of the primary inference; not promotable post-hoc."""
    mkw = _mkw(s); rows = []
    for t in endpoints:
        y = D["y_tr"][t].dropna(); names = [n for n in D["tr_names"] if n in y.index]
        folds = D["folds"].loc[names]; rec = {"endpoint": t, "n": len(names)}
        for sk in mb.FEATURE_SETS:
            oof = mb.cv_oof(mb.assemble(D["blocks_tr"], names, sk), y.loc[names], folds, mkw)
            rec[sk] = round(mb.score_oof(y.loc[names], oof, folds)["pooled"], 3)
        rows.append(rec)
        print("  " + t.ljust(14) + "  " + "  ".join(f"{k}={rec[k]:+.2f}" for k in mb.FEATURE_SETS))
    pd.DataFrame(rows).to_csv(OUT / f"descriptive_{tag}.csv", index=False)
    return rows


def cmd_gdpa3(D, s, endpoints, tag):
    mkw = _mkw(s)
    rows = []
    for t in endpoints:
        ytr = D["y_tr"][t].dropna()
        names = [n for n in D["tr_names"] if n in ytr.index]
        res = mb.gdpa3_bootstrap(D["blocks_tr"], names, D["blocks_te"], D["te_names"],
                                 ytr.loc[names], D["y_te"][t], mkw, n_boot=s["n_boot"])
        rows.append({"endpoint": t, "n_test": res["n_test"],
                     "rho_base": round(res["rho_base"], 3), "rho_full": round(res["rho_full"], 3),
                     "delta": round(res["delta"], 3),
                     "ci_delta_lo": round(res["ci_delta"][0], 3), "ci_delta_hi": round(res["ci_delta"][1], 3)})
        print(f"  {t:14s} n={res['n_test']:2d}  base={res['rho_base']:+.3f} full={res['rho_full']:+.3f}  "
              f"Δ={res['delta']:+.3f}  95%CI[{res['ci_delta'][0]:+.3f},{res['ci_delta'][1]:+.3f}]")
    pd.DataFrame(rows).to_csv(OUT / f"gdpa3_{tag}.csv", index=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "missingness", "descriptive", "increment", "stability", "gdpa3", "all"])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--folds", choices=list(mb.FOLD_COLS), default="isotype",
                    help="which GDPa1 fold column: isotype (primary) or hier (robustness)")
    a = ap.parse_args()

    t0 = time.time()
    D = mb.load_data(fold_col=mb.FOLD_COLS[a.folds])
    print(f"Loaded: GDPa1 train={len(D['tr_names'])}  GDPa3 test={len(D['te_names'])}  "
          f"features {D['n_features']}  folds[{a.folds}]={sorted(D['folds'].unique())}")

    if a.cmd == "smoke":
        s = _settings(full=False); ep = ["HIC"]
        print("\n== SMOKE (fast settings, HIC only) =="); tag = "smoke"
        cmd_missingness(D, s, ep, tag)
        print("\nincrement:"); cmd_increment(D, s, ep, tag)
        print("\nstability:"); cmd_stability(D, s, ep, tag)
        print("\ngdpa3:"); cmd_gdpa3(D, s, ep, tag)
        print(f"\nsmoke OK in {time.time()-t0:.1f}s")
        return

    # tag results by settings + fold split, e.g. increment_full_isotype.csv
    s = _settings(a.full); tag = f"{'full' if a.full else 'fast'}_{a.folds}"; ep = mb.TARGETS
    print(f"\n== {a.cmd} ({tag} settings) ==")
    if a.cmd in ("missingness", "all"):
        cmd_missingness(D, s, ep, tag)
    if a.cmd in ("descriptive", "all"):
        print("\nDescriptive feature-set ladder (standalone CV rho):"); cmd_descriptive(D, s, ep, tag)
    if a.cmd in ("increment", "all"):
        print("\nQ1 increment:"); cmd_increment(D, s, ep, tag)
    if a.cmd in ("stability", "all"):
        print("\nQ2 stability:"); cmd_stability(D, s, ep, tag)
    if a.cmd in ("gdpa3", "all"):
        print("\nGDPa3 external:"); cmd_gdpa3(D, s, ep, tag)
    print(f"\ndone in {time.time()-t0:.1f}s  (results/ *_{tag}.csv)")


if __name__ == "__main__":
    main()
