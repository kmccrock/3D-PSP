"""Uncertainty on the cross-validated increment (JPS Reviewer #1, Q2).

Table 1 reports a permutation p-value but no interval. The permutation test asks whether a
block with no real link to the antibodies could fake this Delta-rho; it never resamples
antibodies, so it says nothing about how precisely Delta-rho is estimated. This adds that.

Three intervals, all PAIRED (the same resample scored under both models, so the two
correlations move together and their difference is what is resampled) and all computed on the
fixed out-of-fold predictions -- i.e. test-sampling variance conditional on the CV procedure,
the same basis as the GDPa3 intervals already in Table 3:

  fold-stratified : resample antibodies WITHIN each shipped fold, preserving fold sizes.
                    PRIMARY. Conditions on the fold design Ginkgo supplied.
  cluster         : resample the 5 shipped folds themselves, with replacement. A literal
                    cluster bootstrap over the grouping provided -- but only 5 units, so it
                    is coarse and reported as a sensitivity, not the headline.
  plain           : resample antibodies ignoring folds. Matches the GDPa3 method exactly.

NOTE ON CLUSTERS: GDPa1 ships fold assignments but not the underlying hierarchical-cluster
IDs, so a finer homology-cluster bootstrap is not possible without re-deriving a clustering of
our own. We deliberately do not do that -- substituting our clustering for theirs would make
the interval depend on a choice we invented.

Seed sensitivity: the published pipeline is DETERMINISTIC given the shipped folds -- LassoCV
uses selection='cyclic' and an integer cv (unshuffled KFold), so random_state does nothing and
re-running returns bit-identical results. The meaningful analogue is therefore the arbitrary
inner-CV split used to pick lambda: we re-run with a shuffled inner KFold over several seeds
and report the spread of Delta-rho.

Usage:  conda run -n pyfeats_cf python increment_ci.py [--n-boot 2000] [--seeds 10] [--quick]
Output: results/increment_ci_<tag>.csv
"""
import argparse
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

import mb

warnings.filterwarnings("ignore")
OUT = Path(os.environ.get(
    "RESULTS_DIR", str(mb.D3 / "model_building" / "results")))
OUT.mkdir(parents=True, exist_ok=True)

# settings of the published full run (run_modeling.py: _mkw + --full preset)
FULL_MKW = dict(kind="cv", cv=5, n_alphas=50, seed=0)


def _rho(y, p):
    if np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return np.nan
    return spearmanr(y, p).correlation


def oof_pair(D, names, y, folds, mkw):
    """Out-of-fold predictions under baseline and full models (the pieces cv_oof throws away)."""
    ob = mb.cv_oof(mb.assemble(D["blocks_tr"], names, mb.BASE), y, folds, mkw)
    of = mb.cv_oof(mb.assemble(D["blocks_tr"], names, mb.FULL), y, folds, mkw)
    return ob, of


def boot_ci(y, ob, of, folds, scheme, n_boot, rng):
    """Paired bootstrap of Delta-rho on fixed OOF predictions. Returns (lo, hi, sd, draws)."""
    yv, bv, fv_ = y.values, ob.values, of.values
    idx_by_fold = [np.where(folds.values == f)[0] for f in sorted(folds.unique())]
    n = len(yv)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        if scheme == "fold-stratified":
            idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_fold])
        elif scheme == "cluster":
            pick = rng.choice(len(idx_by_fold), size=len(idx_by_fold), replace=True)
            idx = np.concatenate([idx_by_fold[k] for k in pick])
        else:                                            # plain
            idx = rng.choice(n, size=n, replace=True)
        draws[i] = _rho(yv[idx], fv_[idx]) - _rho(yv[idx], bv[idx])
    d = draws[~np.isnan(draws)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(d.std(ddof=1)), d


def seed_spread(D, names, y, folds, n_seeds):
    """Delta-rho when the arbitrary inner-CV split for lambda is reshuffled."""
    out = []
    for s in range(n_seeds):
        mkw = dict(FULL_MKW, cv=KFold(5, shuffle=True, random_state=s), seed=s)
        ob, of = oof_pair(D, names, y, folds, mkw)
        out.append(_rho(y.values, of.values) - _rho(y.values, ob.values))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--folds", choices=list(mb.FOLD_COLS), default="isotype")
    ap.add_argument("--quick", action="store_true", help="200 resamples, 3 seeds")
    a = ap.parse_args()
    if a.quick:
        a.n_boot, a.seeds = 200, 3

    tag = a.folds
    D = mb.load_data(mb.FOLD_COLS[a.folds])
    stored = pd.read_csv(OUT / f"increment_full_{'isotype' if a.folds == 'isotype' else ''}.csv".replace("_.csv", ".csv")
                         ).set_index("endpoint")

    rows = []
    for ep in mb.TARGETS:
        y = D["y_tr"][ep].dropna()
        names = [n for n in D["tr_names"] if n in y.index]
        folds = D["folds"].loc[names]
        y = y.loc[names]

        ob, of = oof_pair(D, names, y, folds, FULL_MKW)
        delta = _rho(y.values, of.values) - _rho(y.values, ob.values)

        ref = stored.loc[ep, "delta"] if ep in stored.index else np.nan
        ok = abs(delta - ref) < 5e-4
        print(f"\n=== {ep}  (n={len(names)}) ===")
        print(f"  delta recomputed {delta:+.4f}   published {ref:+.4f}   {'MATCH' if ok else '** MISMATCH **'}")

        rec = {"endpoint": ep, "n": len(names), "delta": round(delta, 4),
               "delta_published": ref, "reproduced": bool(ok)}

        rng = np.random.default_rng(0)
        for scheme in ["fold-stratified", "cluster", "plain"]:
            lo, hi, sd, _ = boot_ci(y, ob, of, folds, scheme, a.n_boot, rng)
            spans0 = lo <= 0 <= hi
            k = scheme.split("-")[0]
            rec |= {f"{k}_lo": round(lo, 4), f"{k}_hi": round(hi, 4),
                    f"{k}_sd": round(sd, 4), f"{k}_spans_zero": bool(spans0)}
            print(f"  {scheme:16s} 95% CI [{lo:+.4f}, {hi:+.4f}]  sd={sd:.4f}"
                  f"   {'spans 0' if spans0 else 'excludes 0'}")

        sv = seed_spread(D, names, y, folds, a.seeds)
        rec |= {"seed_mean": round(float(sv.mean()), 4), "seed_sd": round(float(sv.std(ddof=1)), 4),
                "seed_min": round(float(sv.min()), 4), "seed_max": round(float(sv.max()), 4),
                "n_seeds": a.seeds}
        print(f"  inner-CV reshuffle  mean {sv.mean():+.4f}  sd {sv.std(ddof=1):.4f}"
              f"  range [{sv.min():+.4f}, {sv.max():+.4f}]  over {a.seeds} seeds")
        rows.append(rec)

    df = pd.DataFrame(rows)
    p = OUT / f"increment_ci_{tag}.csv"
    df.to_csv(p, index=False)
    print(f"\nwrote {p}")
    print("\nSUMMARY (primary = fold-stratified):")
    print(df[["endpoint", "delta", "fold_lo", "fold_hi", "fold_spans_zero", "seed_sd"]].to_string(index=False))


if __name__ == "__main__":
    main()
