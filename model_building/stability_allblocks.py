"""Stability selection frequencies for ALL blocks, not just 3D-PSP (JPS Reviewer #1, Q6).

run_modeling.cmd_stability computes a frequency for every column and then keeps only the 3D-PSP
ones (`is3d`), so MOE's own selection frequencies were computed and discarded. The reviewer asks
whether the CDR positive-patch effect survives conditioning on MOE charge/patch features, pI and
CDR length -- all four of which ARE MOE columns (ens_charge, patch_cdr_*, pI_3D, cdr_len) that were
already in the design matrix competing. This records what they scored.

Same settings as the published full run (n_sub=200, subfrac=0.5, LassoCV n_alphas=50, cv=5), and the
3D-PSP frequencies are checked against results/stability_full_isotype.csv so the MOE numbers are
only trusted if the 3D ones reproduce.

NOTE on the ceiling: `ceiling_q95` is defined by permuting the 3D-PSP block, so it is a chance level
for 3D-PSP features only. It is carried here for reference and must NOT be applied to MOE rows.

Usage:  conda run -n pyfeats_cf python stability_allblocks.py [--model MOE+3D] [--quick]
Output: results/stability_allblocks_<tag>.csv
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
FULL_MKW = dict(kind="cv", cv=5, n_alphas=50, seed=0)
N_SUB = 200


def block_of(col, blocks):
    for name in ("MOE", "AbLang2", "3D"):
        if col in blocks[name].columns:
            return "3D-PSP" if name == "3D" else name
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="MOE+3D", choices=["MOE+3D", "MOE+AbLang2+3D"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n_sub = 40 if a.quick else N_SUB

    D = mb.load_data()
    stored = pd.read_csv(OUT / "stability_full_isotype.csv")
    rows, checks = [], []

    for ep in mb.TARGETS:
        y = D["y_tr"][ep].dropna()
        names = [n for n in D["tr_names"] if n in y.index]
        X = mb.assemble(D["blocks_tr"], names, a.model)
        freq = mb.stability(X, y.loc[names], names, FULL_MKW, n_sub=n_sub)

        ref = stored[(stored.endpoint == ep) & (stored.model == a.model)].set_index("feature")["sel_freq"]
        ceiling = stored[(stored.endpoint == ep) & (stored.model == a.model)]["ceiling_q95"].iloc[0] \
            if len(ref) else np.nan

        for col, fr in freq.items():
            rows.append({"endpoint": ep, "model": a.model, "block": block_of(col, D["blocks_tr"]),
                         "feature": col, "sel_freq": round(float(fr), 3),
                         "ceiling_q95_3d_only": ceiling})

        # reproduction check on the 3D rows we already published
        common = [f for f in ref.index if f in freq.index]
        if common:
            diff = np.abs(freq[common].values - ref[common].values)
            checks.append((ep, len(common), float(diff.max()), float(diff.mean())))

    df = pd.DataFrame(rows)
    slug = a.model.replace("+", "_")
    p = OUT / f"stability_allblocks_{slug}_isotype.csv"
    df.to_csv(p, index=False)

    print("\nreproduction check vs published 3D-PSP frequencies (same features):")
    for ep, n, mx, mn in checks:
        flag = "OK" if mx <= 0.06 else "** DRIFT **"
        print(f"  {ep:16s} n={n:3d}  max|diff|={mx:.3f}  mean|diff|={mn:.3f}  {flag}")

    print(f"\nwrote {p}  ({len(df)} rows, n_sub={n_sub})")

    print("\n" + "=" * 92)
    print(f"AC-SINS — top 12 by selection frequency, ALL blocks  [{a.model}]")
    print("=" * 92)
    acs = df[df.endpoint == "AC-SINS_pH7.4"].sort_values("sel_freq", ascending=False)
    print(acs.head(12)[["block", "feature", "sel_freq"]].to_string(index=False))

    print("\nThe four variables the reviewer names:")
    named = ["ens_charge", "patch_cdr_pos", "pI_3D", "cdr_len"]
    sub = acs[acs.feature.isin(named)]
    print(sub[["block", "feature", "sel_freq"]].to_string(index=False) if len(sub) else "  (none found)")
    tgt = acs[acs.feature == "cdr_elec_pos_bigarea"]
    if len(tgt):
        print(f"\n  3D-PSP cdr_elec_pos_bigarea : {tgt.iloc[0]['sel_freq']:.3f}")
    print("\nper-block mean / max selection frequency (AC-SINS):")
    print(acs.groupby("block")["sel_freq"].agg(["size", "mean", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
