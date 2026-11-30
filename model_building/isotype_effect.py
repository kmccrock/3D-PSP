"""How much do isotype and light-chain type carry, and would adding them help? (JPS Reviewer #1, Q7)

Q7 asks how isotype, light-chain type and the constant domains are handled, and why the Fc is excluded
when AC-SINS, Tm2 and Titer plausibly depend on it. The scope answer is that all three feature blocks
are Fv-only by construction, not by choice (see the response letter). This script supplies the
quantitative half: what the two categorical labels we DO have are worth.

Two measurements per endpoint:

  ASSOCIATION -- Kruskal-Wallis across hc_subtype (IgG1/IgG2/IgG4) and Mann-Whitney across lc_subtype
    (Kappa/Lambda), plus epsilon-squared as a rank-based effect size. Purely descriptive: it says
    whether the assay value depends on the label at all.

  INCREMENT -- OOF Spearman with and without the two labels one-hot encoded and appended to the
    design matrix, under the published CV protocol and folds. Note the folds are already
    isotype-STRATIFIED, so every fold carries the isotype mix of the whole cohort; this measures
    whether isotype adds signal, on top of a design that already balances it.

Isotype is a proxy for the constant region, not a substitute for it: IgG1/2/4 differ in hinge and
CH2-CH3, so a non-zero increment indicates the Fc matters without saying which part. Report it that
way.

Usage:  conda run -n pyfeats_cf python isotype_effect.py
Output: results/isotype_effect.csv
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

import mb

warnings.filterwarnings("ignore")
OUT = Path(os.environ.get(
    "RESULTS_DIR", str(mb.D3 / "model_building" / "results")))
OUT.mkdir(parents=True, exist_ok=True)
FULL_MKW = dict(kind="cv", cv=5, n_alphas=50, seed=0)   # published settings
META = ["hc_subtype", "lc_subtype"]


def eps_squared(groups, n):
    """Rank-based effect size for Kruskal-Wallis: H / (n - 1), in [0, 1]."""
    H = kruskal(*groups).statistic
    return float(H / (n - 1))


def main():
    D = mb.load_data()
    g1 = pd.read_csv(mb.TRAIN / "GDPa1_v1.2_20250814.csv").set_index("antibody_name")
    meta = g1.loc[D["tr_names"], META]

    print("cohort composition")
    for c in META:
        print(f"  {c}: " + ", ".join(f"{k} {v}" for k, v in meta[c].value_counts().items()))

    rows = []
    for ep in mb.TARGETS:
        y = D["y_tr"][ep].dropna()
        names = [n for n in D["tr_names"] if n in y.index]
        folds, yv = D["folds"].loc[names], y.loc[names]
        md = meta.loc[names]

        rec = {"endpoint": ep, "n": len(names)}

        # --- association ---
        hc = [yv[md.hc_subtype == k].values for k in md.hc_subtype.dropna().unique()]
        hc = [a for a in hc if len(a) >= 5]
        if len(hc) >= 2:
            rec["hc_kruskal_p"] = round(float(kruskal(*hc).pvalue), 4)
            rec["hc_eps_sq"] = round(eps_squared(hc, len(yv)), 4)
        ka = yv[md.lc_subtype == "Kappa"].values
        la = yv[md.lc_subtype == "Lambda"].values
        if len(ka) >= 5 and len(la) >= 5:
            rec["lc_mwu_p"] = round(float(mannwhitneyu(ka, la).pvalue), 4)
            rec["lc_median_diff"] = round(float(np.median(la) - np.median(ka)), 4)

        # --- increment from adding the two labels ---
        dummies = pd.get_dummies(md, columns=META, drop_first=True).astype(float)
        for tag, key in [("base", mb.BASE), ("full", mb.FULL)]:
            X = mb.assemble(D["blocks_tr"], names, key)
            r0 = mb._rho(yv.values, mb.cv_oof(X, yv, folds, FULL_MKW).values)
            Xm = pd.concat([X, dummies], axis=1)
            r1 = mb._rho(yv.values, mb.cv_oof(Xm, yv, folds, FULL_MKW).values)
            rec |= {f"rho_{tag}": round(r0, 4), f"rho_{tag}_plus_iso": round(r1, 4),
                    f"delta_{tag}": round(r1 - r0, 4)}

        # Does the PAPER's increment survive conditioning on isotype? If 3D-PSP were partly a proxy
        # for the constant region, the increment would collapse once the labels are in the model.
        rec["delta_3dpsp"] = round(rec["rho_full"] - rec["rho_base"], 4)
        rec["delta_3dpsp_given_iso"] = round(rec["rho_full_plus_iso"] - rec["rho_base_plus_iso"], 4)
        rec["retained_frac"] = (round(rec["delta_3dpsp_given_iso"] / rec["delta_3dpsp"], 3)
                                if abs(rec["delta_3dpsp"]) > 1e-9 else np.nan)
        rows.append(rec)

        print(f"\n{ep}  (n={len(names)})")
        print(f"  hc_subtype  Kruskal p={rec.get('hc_kruskal_p')}  eps^2={rec.get('hc_eps_sq')}")
        print(f"  lc_subtype  MWU p={rec.get('lc_mwu_p')}  median(Lambda-Kappa)={rec.get('lc_median_diff')}")
        print(f"  + labels on baseline : {rec['rho_base']:+.4f} -> {rec['rho_base_plus_iso']:+.4f}"
              f"  ({rec['delta_base']:+.4f})")
        print(f"  + labels on full     : {rec['rho_full']:+.4f} -> {rec['rho_full_plus_iso']:+.4f}"
              f"  ({rec['delta_full']:+.4f})")
        print(f"  3D-PSP increment     : {rec['delta_3dpsp']:+.4f} unconditioned ->"
              f" {rec['delta_3dpsp_given_iso']:+.4f} given isotype  "
              f"({rec['retained_frac']:.0%} retained)" if rec["retained_frac"] == rec["retained_frac"]
              else "")

    df = pd.DataFrame(rows)
    p = OUT / "isotype_effect.csv"
    df.to_csv(p, index=False)
    print("\n" + "=" * 104)
    print(df[["endpoint", "n", "hc_kruskal_p", "hc_eps_sq", "lc_mwu_p", "delta_base", "delta_full",
              "delta_3dpsp", "delta_3dpsp_given_iso", "retained_frac"]].to_string(index=False))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
