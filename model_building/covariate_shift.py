"""Measured GDPa1 -> GDPa3 covariate shift, per block (JPS Reviewer #1, Q4).

The reviewer asks what the shift IS, and whether it differs between 3D-PSP and MOE. That second
half is the premise under our claim that MOE degrades more under the shift: if MOE's representation
is also the one that moves more, the two facts line up; if both move equally, the differential
degradation needs a different explanation.

PRIMARY -- per-feature standardized mean difference.
    smd_j = (mean_g3_j - mean_g1_j) / sqrt((var_g1_j + var_g3_j) / 2)
One number per feature, so a block with 97 columns is neither advantaged nor penalized against one
with 46; the capacity confound that afflicts any multivariate distance simply does not arise.
Reported as a DISTRIBUTION per block (median, IQR, tail fractions against the conventional
0.25 / 0.5 / 1.0 balance thresholds). SMD captures location only, so the log variance ratio is
reported alongside for scale.

No p-value is attached to the MOE-vs-3D-PSP comparison of these distributions: features within a
block are strongly correlated, so the 46 and 97 values are not independent draws and any rank test
would overstate its own precision. The `colboot` interval below has the same defect and is named
accordingly -- it describes spread ACROSS COLUMNS, not sampling evidence about the shift.

SECONDARY -- domain-classifier AUC at MATCHED dimensionality.
    Logistic regression, GDPa1 vs GDPa3 as the label, 5-fold stratified CV, AUC on held-out rows.
A classifier given more columns separates better for free, so every block is evaluated at k = 46
(MOE's width, the narrowest): MOE uses all 46 (5 CV seeds); 3D-PSP and AbLang2 are scored over
N_DRAW random 46-column subsets and the AUC distribution is reported. This is the multivariate check
-- it sees joint shift that marginal SMDs miss -- at the cost of answering a slightly different
question (separability, not distance).

Usage:  conda run -n pyfeats_cf python covariate_shift.py [--draws 100] [--quick] [--no-auc]
Output: results/covariate_shift_features.csv, results/covariate_shift_summary.csv
"""
import os
from pathlib import Path
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import mb

warnings.filterwarnings("ignore")
OUT = Path(os.environ.get("RESULTS_DIR", str(mb.D3 / "model_building" / "results")))
OUT.mkdir(parents=True, exist_ok=True)
BLOCKS = {"MOE": "MOE", "AbLang2": "AbLang2", "3D-PSP": "3D"}
K_MATCH = 46          # MOE's width -- the narrowest block, so no block is upsampled
N_DRAW = 100


def shared_frame(tr, te):
    """Columns present in both the GDPa1 and GDPa3 versions of a block, NaNs filled with the GDPa1
    median (test rows never see their own median -- that would leak test location into the very
    comparison being measured)."""
    cols = [c for c in tr.columns if c in te.columns]
    a, b = tr[cols].copy(), te[cols].copy()
    med = a.median()
    n_nan = int(a.isna().sum().sum() + b.isna().sum().sum())
    return a.fillna(med), b.fillna(med), n_nan


def smd_table(a, b):
    m1, m3 = a.mean(), b.mean()
    v1, v3 = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt((v1 + v3) / 2.0).replace(0.0, np.nan)
    smd = (m3 - m1) / pooled
    lvr = np.log((v3 + 1e-12) / (v1 + 1e-12))
    return pd.DataFrame({"mean_g1": m1, "mean_g3": m3, "sd_pooled": pooled,
                         "smd": smd, "abs_smd": smd.abs(), "log_var_ratio": lvr})


def domain_auc(a, b, cols, seed):
    X = np.vstack([a[cols].values, b[cols].values])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced"))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=N_DRAW)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-auc", action="store_true", help="SMD only")
    A = ap.parse_args()
    if A.quick:
        A.draws = 10

    D = mb.load_data()
    print(f"GDPa1 n={len(D['tr_names'])}   GDPa3 n={len(D['te_names'])}")

    feat_rows, summ, draws = [], [], []
    for label, key in BLOCKS.items():
        tr, te, n_nan = shared_frame(D["blocks_tr"][key], D["blocks_te"][key])
        t = smd_table(tr, te)
        t.insert(0, "block", label)
        t.index.name = "feature"
        feat_rows.append(t.reset_index())

        s = t["abs_smd"].dropna()
        rec = {"block": label, "n_features_shared": tr.shape[1],
               "n_features_block": D["blocks_tr"][key].shape[1], "n_imputed_cells": n_nan,
               "abs_smd_median": s.median(), "abs_smd_mean": s.mean(),
               "abs_smd_q25": s.quantile(.25), "abs_smd_q75": s.quantile(.75),
               "abs_smd_max": s.max(),
               "frac_gt_025": (s > .25).mean(), "frac_gt_050": (s > .50).mean(),
               "frac_gt_100": (s > 1.0).mean(),
               "median_abs_log_var_ratio": t["log_var_ratio"].abs().median()}

        # spread across columns only -- NOT a confidence interval on the shift (features correlated)
        rng = np.random.default_rng(0)
        bs = [np.median(rng.choice(s.values, size=len(s), replace=True)) for _ in range(2000)]
        rec["abs_smd_median_colboot_lo"] = float(np.percentile(bs, 2.5))
        rec["abs_smd_median_colboot_hi"] = float(np.percentile(bs, 97.5))

        if not A.no_auc:
            cols = list(tr.columns)
            if len(cols) <= K_MATCH:
                au = np.array([domain_auc(tr, te, cols, s_) for s_ in range(5)])
                rec["auc_k"], rec["auc_subsampled"] = len(cols), False
            else:
                rs = np.random.default_rng(1)
                au = np.array([domain_auc(tr, te, list(rs.choice(cols, K_MATCH, replace=False)), d)
                               for d in range(A.draws)])
                rec["auc_k"], rec["auc_subsampled"] = K_MATCH, True
            rec.update({"auc_mean": au.mean(), "auc_sd": au.std(ddof=1),
                        "auc_lo": np.percentile(au, 2.5), "auc_hi": np.percentile(au, 97.5),
                        "auc_n_draws": len(au)})
            draws.append(pd.DataFrame({"block": label, "draw": np.arange(len(au)), "auc": au}))
            # how often does a random k=46 subset of this block separate as well as MOE itself?
            if label == "MOE":
                rec["auc_frac_ge_moe"] = 1.0
            else:
                moe_mean = next(r["auc_mean"] for r in summ if r["block"] == "MOE")
                rec["auc_frac_ge_moe"] = float((au >= moe_mean).mean())
        summ.append(rec)

        print(f"\n--- {label}  ({tr.shape[1]} shared cols, {n_nan} cells imputed) ---")
        print(f"  |SMD| median {s.median():.3f}  mean {s.mean():.3f}  IQR "
              f"[{s.quantile(.25):.3f}, {s.quantile(.75):.3f}]  max {s.max():.3f}")
        print(f"  frac |SMD| > 0.25 {(s > .25).mean():.3f}   > 0.50 {(s > .50).mean():.3f}"
              f"   > 1.00 {(s > 1.0).mean():.3f}")
        print(f"  median |log var ratio| {t['log_var_ratio'].abs().median():.3f}")
        if not A.no_auc:
            print(f"  domain AUC @k={rec['auc_k']}  {rec['auc_mean']:.3f} +/- {rec['auc_sd']:.3f}"
                  f"  [{rec['auc_lo']:.3f}, {rec['auc_hi']:.3f}]  ({rec['auc_n_draws']} draws)")
        print("  most-shifted features:")
        print(t.sort_values("abs_smd", ascending=False).head(6)[["smd", "log_var_ratio"]]
              .round(3).to_string())

    F = pd.concat(feat_rows, ignore_index=True)
    S = pd.DataFrame(summ)
    F.to_csv(OUT / "covariate_shift_features.csv", index=False)
    S.to_csv(OUT / "covariate_shift_summary.csv", index=False)
    if draws:
        pd.concat(draws, ignore_index=True).to_csv(OUT / "covariate_shift_auc_draws.csv", index=False)

    print("\n" + "=" * 100)
    print("SUMMARY -- is MOE's representation more shifted than 3D-PSP's?")
    print("=" * 100)
    show = ["block", "n_features_shared", "abs_smd_median", "abs_smd_mean",
            "frac_gt_025", "frac_gt_050"] + ([] if A.no_auc else
                                             ["auc_k", "auc_mean", "auc_sd", "auc_frac_ge_moe"])
    print(S[show].round(3).to_string(index=False))
    print(f"\nwrote {OUT / 'covariate_shift_features.csv'}")
    print(f"wrote {OUT / 'covariate_shift_summary.csv'}")


if __name__ == "__main__":
    main()
