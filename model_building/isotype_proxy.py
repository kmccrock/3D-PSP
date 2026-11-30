"""Can Fv descriptors predict isotype at all, and is the Tm2 conditioning result trustworthy?

Two checks on the claim that 3D-PSP's Tm2 increment was partly "standing in for" the constant region.

CHECK 1 -- is the proxy route even open?
    There is no physical route: an Fv surface descriptor cannot sense CH2. The only possible route is
    statistical confounding -- isotype choice correlates with the therapeutic program and germline
    lineage, lineage fixes the framework sequence, and the framework shapes the Fv surface. That
    predicts Fv descriptors should be able to CLASSIFY isotype. If they cannot, the proxy explanation
    is dead and the shrinking increment needs a different explanation.
    Multinomial logistic regression, 5-fold stratified CV, macro one-vs-rest AUC, per block.
    Chance = 0.5.

CHECK 2 -- is the Tm2 comparison like-for-like?
    Tm2's baseline (MOE u AbLang2) selects ZERO features in two of the five folds, so it emits a
    constant prediction there. Adding isotype dummies may simply give that degenerate baseline
    something selectable, raising the baseline rho for a reason unrelated to 3D-PSP. If so, the
    increment "shrinking" is an artifact of the floor moving, not of 3D-PSP losing explanatory power,
    and the 30%-retained figure is not interpretable. Counts non-zero coefficients per fold in all
    four models.

Usage:  conda run -n pyfeats_cf python isotype_proxy.py
Output: results/isotype_proxy.csv
"""
import os
from pathlib import Path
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
FULL_MKW = dict(kind="cv", cv=5, n_alphas=50, seed=0)


def classify_auc(X, lab, seed=0):
    """Macro one-vs-rest AUC for predicting a categorical label from a feature block."""
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000, C=0.1, class_weight="balanced"))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X.values, lab.values, cv=cv, method="predict_proba")
    classes = np.unique(lab.values)
    if len(classes) == 2:
        return roc_auc_score((lab.values == classes[1]).astype(int), p[:, 1])
    return roc_auc_score(lab.values, p, multi_class="ovr", average="macro")


def nonzero_per_fold(X, y, folds):
    """Non-zero Lasso coefficients in each fold's fitted model."""
    out = []
    for fv in sorted(folds.unique()):
        tr = folds[folds != fv].index
        m = mb.make_model(**FULL_MKW)
        m.fit(X.loc[tr].values, y.loc[tr].values)
        out.append(int((m[-1].coef_ != 0).sum()))
    return out


def main():
    D = mb.load_data()
    g1 = pd.read_csv(mb.TRAIN / "GDPa1_v1.2_20250814.csv").set_index("antibody_name")

    # ---------------- CHECK 1 ----------------
    print("=" * 88)
    print("CHECK 1 -- can each block classify isotype / light-chain type?  (chance = 0.500)")
    print("=" * 88)
    rows = []
    for label_col in ["hc_subtype", "lc_subtype"]:
        lab = g1.loc[D["tr_names"], label_col].dropna()
        names = [n for n in D["tr_names"] if n in lab.index]
        lab = lab.loc[names]
        print(f"\n{label_col}: " + ", ".join(f"{k} {v}" for k, v in lab.value_counts().items()))
        for blk in ["MOE", "AbLang2", "3D-PSP"]:
            X = mb.assemble(D["blocks_tr"], names, blk)
            aucs = [classify_auc(X, lab, s) for s in range(3)]
            a, sd = float(np.mean(aucs)), float(np.std(aucs, ddof=1))
            rows.append({"check": "classify", "label": label_col, "block": blk,
                         "auc_mean": round(a, 4), "auc_sd": round(sd, 4)})
            print(f"  {blk:9s} macro OVR AUC {a:.3f} +/- {sd:.3f}")

    # ---------------- CHECK 2 ----------------
    print("\n" + "=" * 88)
    print("CHECK 2 -- Tm2 fold-wise model size, with and without the isotype dummies")
    print("=" * 88)
    ep = "Tm2"
    y = D["y_tr"][ep].dropna()
    names = [n for n in D["tr_names"] if n in y.index]
    folds, yv = D["folds"].loc[names], y.loc[names]
    dummies = pd.get_dummies(g1.loc[names, ["hc_subtype", "lc_subtype"]],
                             columns=["hc_subtype", "lc_subtype"], drop_first=True).astype(float)

    for tag, key in [("baseline", mb.BASE), ("full", mb.FULL)]:
        X = mb.assemble(D["blocks_tr"], names, key)
        a = nonzero_per_fold(X, yv, folds)
        b = nonzero_per_fold(pd.concat([X, dummies], axis=1), yv, folds)
        rows.append({"check": "tm2_model_size", "label": tag, "block": key,
                     "nonzero_per_fold": str(a), "nonzero_per_fold_plus_iso": str(b)})
        print(f"  {tag:9s} ({key})")
        print(f"      without isotype : {a}   degenerate folds: {sum(v == 0 for v in a)}")
        print(f"      with isotype    : {b}   degenerate folds: {sum(v == 0 for v in b)}")

    df = pd.DataFrame(rows)
    p = OUT / "isotype_proxy.csv"
    df.to_csv(p, index=False)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
