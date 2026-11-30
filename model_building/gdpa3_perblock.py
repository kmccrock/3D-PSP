"""GDPa3 held-out per-feature-set performance (train once on all GDPa1, predict GDPa3).
Split-independent (no folds). Writes results/descriptive_gdpa3.csv, and a paired-bootstrap CI for the
HIC 3D-PSP-alone vs MOE-alone difference (the out-of-distribution transfer finding). Run in pyfeats_cf."""
import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import mb  # noqa: E402  (run from model_building/)

RES = Path(os.environ.get("RESULTS_DIR", str(Path(__file__).resolve().parent / "results")))
RES.mkdir(parents=True, exist_ok=True)
SETS = ["MOE", "AbLang2", "3D-PSP", "MOE+AbLang2", "MOE+3D", "AbLang2+3D", "MOE+AbLang2+3D"]
EP = ["HIC", "AC-SINS_pH7.4", "PR_CHO", "Titer", "Tm2"]
mkw = dict(kind="cv", cv=5, n_alphas=50, seed=0)


def fit_predict(D, trn, ten, ytr, s):
    m = mb.make_model(**mkw)
    m.fit(mb.assemble(D["blocks_tr"], trn, s).values, ytr.loc[trn].values)
    return m.predict(mb.assemble(D["blocks_te"], ten, s).values)


def main():
    D = mb.load_data()
    rows = []
    hic_preds = {}
    for ep in EP:
        ytr = D["y_tr"][ep].dropna(); trn = [n for n in D["tr_names"] if n in ytr.index]
        yte = D["y_te"][ep].dropna(); ten = [n for n in D["te_names"] if n in yte.index]
        rec = {"endpoint": ep, "n_test": len(ten)}
        for s in SETS:
            pred = fit_predict(D, trn, ten, ytr, s)
            rec[s] = mb._rho(yte.loc[ten].values, pred)
            if ep == "HIC" and s in ("MOE", "3D-PSP"):
                hic_preds[s] = (yte.loc[ten].values, pred)
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("endpoint")
    df.to_csv(RES / "descriptive_gdpa3.csv")
    print("wrote results/descriptive_gdpa3.csv")
    print(df.round(3).to_string())

    # paired bootstrap: rho(3D-PSP) - rho(MOE) on GDPa3 HIC (same resample both models)
    yv, p3 = hic_preds["3D-PSP"]; _, pm = hic_preds["MOE"]
    rng = np.random.default_rng(0); n = len(yv); d = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        d.append(mb._rho(yv[idx], p3[idx]) - mb._rho(yv[idx], pm[idx]))
    d = np.array(d)
    r3, rm = mb._rho(yv, p3), mb._rho(yv, pm)
    ci_lo, ci_hi = np.nanquantile(d, .025), np.nanquantile(d, .975)
    print("\nHIC GDPa3  rho(3D-PSP)=%.3f  rho(MOE)=%.3f  diff=%.3f  95%% CI [%.3f, %.3f]  P(diff>0)=%.2f" % (
        r3, rm, r3 - rm, ci_lo, ci_hi, float(np.mean(d > 0))))
    # persist for the table generator (anti-drift): 3D-PSP-alone vs MOE-alone single-block comparison
    pd.DataFrame([{"endpoint": "HIC", "n_test": len(yv), "rho_moe": rm, "rho_3d": r3,
                   "diff": r3 - rm, "ci_lo": ci_lo, "ci_hi": ci_hi}]).to_csv(
        RES / "gdpa3_hic_singleblock.csv", index=False)
    print("wrote results/gdpa3_hic_singleblock.csv")


if __name__ == "__main__":
    main()
