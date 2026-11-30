"""Re-run the primary block-joint permutation test (isotype split, seed=0, n_perm=1000) but KEEP the full
null Delta-rho draws, so the appendix can show the permutation null distributions behind Table 1. Same settings
as run_modeling.py --full cmd_increment, so delta_obs / p_perm reproduce the reported table exactly.
Writes results/perm_nulls_isotype.npz. Run in pyfeats_cf from model_building/."""
import os
import warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import mb  # noqa: E402

OUT = Path(os.environ.get("RESULTS_DIR", str(Path(__file__).resolve().parent / "results")))
OUT.mkdir(parents=True, exist_ok=True)
EP = ["HIC", "AC-SINS_pH7.4", "PR_CHO", "Titer", "Tm2"]
mkw = dict(kind="cv", cv=5, n_alphas=50, seed=0)   # matches run_modeling _mkw(full)


def main():
    D = mb.load_data(fold_col=mb.FOLD_COLS["isotype"])
    nulls, obs, pvals = {}, {}, {}
    for t in EP:
        y = D["y_tr"][t].dropna()
        names = [n for n in D["tr_names"] if n in y.index]
        folds = D["folds"].loc[names]
        r = mb.perm_increment(D["blocks_tr"], names, y.loc[names], folds, mkw,
                              n_perm=1000, seed=0, return_null=True)
        nulls[t] = r["null"]; obs[t] = r["delta_obs"]; pvals[t] = r["p_perm"]
        print(f"  {t:14s} delta_obs={r['delta_obs']:+.4f}  p_perm={r['p_perm']:.4f}  "
              f"null_q95={r['null_q95']:+.4f}")
    np.savez_compressed(
        OUT / "perm_nulls_isotype.npz",
        endpoints=np.array(EP),
        **{f"null__{t}": nulls[t] for t in EP},
        delta_obs=np.array([obs[t] for t in EP]),
        p_perm=np.array([pvals[t] for t in EP]),
    )
    print("wrote results/perm_nulls_isotype.npz")


if __name__ == "__main__":
    main()
