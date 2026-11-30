"""
3D-PSP modeling — see model_building/modeling_methods.md. All five endpoints tested symmetrically.

Two questions:
  Q1 increment  : does 3D-PSP add predictive value beyond MOE+AbLang2? (paired 5-fold CV Delta-rho +
                  block-joint permutation test that RE-TUNES lambda inside every shuffle) [R2]
  Q2 importance : which 3D-PSP features are consistently selected competing with the baselines?
                  (stability selection, block-joint shuffle-calibrated ceiling [R5a], union + MOE+3D [R5b])
External        : GDPa3 paired bootstrap CIs (train once, resample the fixed test set only).

Join key across all sources = `antibody_name` (matches features_3d.npz ids). Folds = hierarchical_cluster_fold.
Nested/leakage-safe: StandardScaler + lambda selection fit on training rows only, per fold. Heavy loops
(permutations, subsamples) run in parallel via joblib; models are specified by a picklable dict `model_kw`.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
D3 = ROOT / "3D-PSP"
TRAIN = ROOT / "data" / "train"
TEST = ROOT / "data" / "test"

TARGETS = ["HIC", "AC-SINS_pH7.4", "PR_CHO", "Titer", "Tm2"]
PRIMARY = ["HIC", "AC-SINS_pH7.4", "PR_CHO"]
CONTROLS = ["Titer", "Tm2"]
# GDPa1 ships three fold columns. Primary = isotype-stratified (matches the competition);
# hierarchical_cluster = non-isotype robustness split; random = leaky across homologs (not used).
FOLD_COL = "hierarchical_cluster_IgG_isotype_stratified_fold"
FOLD_COLS = {"isotype": "hierarchical_cluster_IgG_isotype_stratified_fold",
             "hier": "hierarchical_cluster_fold"}

FEATURE_SETS = {
    "MOE": ["MOE"], "AbLang2": ["AbLang2"], "3D-PSP": ["3D"],
    "MOE+AbLang2": ["MOE", "AbLang2"],             # baseline-to-beat
    "MOE+AbLang2+3D": ["MOE", "AbLang2", "3D"],    # test model
    "MOE+3D": ["MOE", "3D"],                        # clean Q2 head-to-head [R5b]
    "AbLang2+3D": ["AbLang2", "3D"],
}
BASE, FULL = "MOE+AbLang2", "MOE+AbLang2+3D"


# ── data ─────────────────────────────────────────────────────────────────────
def _frozen_3d():
    lines = (D3 / "feature_generation" / "frozen_feature_list_3d.txt").read_text().splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


def _numeric(df, drop):
    df = df.drop(columns=[c for c in drop if c in df.columns], errors="ignore")
    return df.select_dtypes(include=[np.number])


def load_data(fold_col=FOLD_COL):
    frozen = _frozen_3d()
    # The descriptor matrix defaults to the published one. Set FEATURES_3D to an
    # absolute path to model a different matrix (e.g. the rerun on surfaces from
    # the SURFMAP-patched image) without disturbing the published file.
    feat_path = os.environ.get(
        "FEATURES_3D", str(D3 / "generated_output" / "full_run" / "features_3d.npz"))
    print(f"[mb] descriptor matrix: {feat_path}", flush=True)
    f = np.load(feat_path, allow_pickle=True)
    X3all = pd.DataFrame(f["X"], columns=[str(c) for c in f["feature_names"]],
                         index=[str(x) for x in f["ids"]])[frozen]
    moe_tr = _numeric(pd.read_csv(TRAIN / "MOE_properties.csv").set_index("antibody_name"), ["antibody_id", "mseq"])
    ab_tr = _numeric(pd.read_csv(TRAIN / "ablang2_embeddings.csv").set_index("antibody_name"), ["antibody_id"])
    moe_te = _numeric(pd.read_csv(TEST / "MOE_properties_test.csv").set_index("antibody_name"), ["antibody_id", "mseq"])
    ab_te = _numeric(pd.read_csv(TEST / "ablang2_embeddings_test.csv").set_index("antibody_name"), ["antibody_id"])
    g1 = pd.read_csv(TRAIN / "GDPa1_v1.2_20250814.csv").set_index("antibody_name")
    g3 = pd.read_csv(TEST / "GDPa3_in_GDPa1_format.csv").set_index("antibody_name")

    tr = sorted(set(moe_tr.index) & set(ab_tr.index) & set(X3all.index) & set(g1.index))
    te = sorted(set(moe_te.index) & set(ab_te.index) & set(X3all.index) & set(g3.index))
    return {
        "tr_names": tr, "te_names": te,
        "blocks_tr": {"MOE": moe_tr.loc[tr], "AbLang2": ab_tr.loc[tr], "3D": X3all.loc[tr]},
        "blocks_te": {"MOE": moe_te.loc[te], "AbLang2": ab_te.loc[te], "3D": X3all.loc[te]},
        "y_tr": g1.loc[tr, TARGETS], "y_te": g3.loc[te, TARGETS],
        "folds": g1.loc[tr, fold_col].astype(int),
        "n_features": {k: v.shape[1] for k, v in {"MOE": moe_tr, "AbLang2": ab_tr, "3D": X3all}.items()},
    }


def assemble(blocks, names, set_key):
    return pd.concat([blocks[b].loc[names] for b in FEATURE_SETS[set_key]], axis=1)


def perm_block(block, names, rng):
    """Block-joint row permutation: shuffle which antibody each 3D vector attaches to (keeps 3D internal
    correlation intact so null features split votes like real ones) [R5a]."""
    vals = block.loc[names].values
    return pd.DataFrame(vals[rng.permutation(len(names))], index=names, columns=block.columns)


# ── model + scoring ──────────────────────────────────────────────────────────
def make_model(kind="cv", cv=5, n_alphas=30, seed=0):
    """Standardize (train-only) then Lasso with lambda by inner CV [plan] — re-fit each call, so
    permutations re-select lambda [R2]."""
    est = LassoCV(cv=cv, n_alphas=n_alphas, random_state=seed, max_iter=20000)
    return make_pipeline(StandardScaler(), est)


def _rho(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return spearmanr(a, b).correlation


def cv_oof(X, y, folds, model_kw):
    oof = pd.Series(np.nan, index=X.index)
    for fv in sorted(folds.unique()):
        tr, te = folds[folds != fv].index, folds[folds == fv].index
        m = make_model(**model_kw)
        m.fit(X.loc[tr].values, y.loc[tr].values)
        oof.loc[te] = m.predict(X.loc[te].values)
    return oof


def score_oof(y, oof, folds):
    """Pooled rho, within-fold rho mean/sd, and fold-mean-centred pooled rho (between-cluster check) [R3]."""
    perfold = [_rho(y.loc[folds == fv].values, oof.loc[folds == fv].values) for fv in sorted(folds.unique())]
    yc = y - y.groupby(folds).transform("mean")
    oc = oof - oof.groupby(folds).transform("mean")
    return {"pooled": _rho(y.values, oof.values), "perfold": perfold,
            "perfold_mean": float(np.nanmean(perfold)), "perfold_sd": float(np.nanstd(perfold)),
            "fold_centered": _rho(yc.values, oc.values)}


# ── Q1: increment + permutation ──────────────────────────────────────────────
def increment(blocks, names, y, folds, model_kw, base=BASE, full=FULL):
    sb = score_oof(y, cv_oof(assemble(blocks, names, base), y, folds, model_kw), folds)
    sf = score_oof(y, cv_oof(assemble(blocks, names, full), y, folds, model_kw), folds)
    return {"rho_base": sb, "rho_full": sf, "delta_pooled": sf["pooled"] - sb["pooled"]}


def _perm_delta(blocks, names, y, folds, model_kw, rho_base, seed_i, full):
    rng = np.random.default_rng(seed_i)
    pblocks = dict(blocks); pblocks["3D"] = perm_block(blocks["3D"], names, rng)
    return score_oof(y, cv_oof(assemble(pblocks, names, full), y, folds, model_kw), folds)["pooled"] - rho_base


def perm_increment(blocks, names, y, folds, model_kw, n_perm=1000, seed=0, n_jobs=-1, base=BASE, full=FULL,
                   return_null=False):
    """Block-joint permute the 3D rows, RE-RUN the whole nested CV (lambda re-tuned) [R2]. Baseline is
    constant across shuffles (never sees 3D)."""
    rho_base = score_oof(y, cv_oof(assemble(blocks, names, base), y, folds, model_kw), folds)["pooled"]
    obs = score_oof(y, cv_oof(assemble(blocks, names, full), y, folds, model_kw), folds)["pooled"] - rho_base
    seeds = np.random.default_rng(seed).integers(0, 2**31, n_perm)
    null = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_perm_delta)(blocks, names, y, folds, model_kw, rho_base, int(sd), full) for sd in seeds))
    p = (1 + np.sum(null >= obs)) / (1 + n_perm)                      # Phipson-Smyth one-sided [R]
    out = {"delta_obs": float(obs), "p_perm": float(p),
           "null_mean": float(np.nanmean(null)), "null_q95": float(np.nanquantile(null, 0.95)), "n_perm": n_perm}
    if return_null:
        out["null"] = null                                           # full Δρ null draws (for the appendix figure)
    return out


# ── Q2: stability selection ──────────────────────────────────────────────────
def _fit_nonzero(X, y, idx, model_kw):
    m = make_model(**model_kw); m.fit(X.iloc[idx].values, y.iloc[idx].values)
    return (np.abs(m.named_steps[list(m.named_steps)[-1]].coef_) > 0).astype(float)


def stability(X, y, names, model_kw, n_sub=200, subfrac=0.5, seed=0, n_jobs=-1):
    """Selection frequency per feature over subsamples (Lasso nonzero == selected)."""
    k = int(round(subfrac * len(names)))
    rng = np.random.default_rng(seed)
    subs = [rng.choice(len(names), size=k, replace=False) for _ in range(n_sub)]
    counts = np.sum(Parallel(n_jobs=n_jobs)(delayed(_fit_nonzero)(X, y, idx, model_kw) for idx in subs), axis=0)
    return pd.Series(counts / n_sub, index=X.columns)


def _ceiling_one(blocks, names, y, model_kw, set_key, is3d, n_sub, subfrac, seed_i):
    rng = np.random.default_rng(seed_i)
    pblocks = dict(blocks); pblocks["3D"] = perm_block(blocks["3D"], names, rng)
    Xp = assemble(pblocks, names, set_key)
    freq = stability(Xp, y, names, model_kw, n_sub=n_sub, subfrac=subfrac, seed=int(rng.integers(2**31)), n_jobs=1)
    return float(np.nanmax(freq.values[is3d])) if is3d.any() else np.nan


def stability_ceiling(blocks, names, y, model_kw, set_key, n_perm=30, n_sub=100, subfrac=0.5, seed=0, n_jobs=-1):
    """Null ceiling: block-joint permute 3D, run stability, record MAX 3D selection freq by chance [R5a]."""
    is3d = assemble(blocks, names, set_key).columns.isin(blocks["3D"].columns)
    seeds = np.random.default_rng(seed).integers(0, 2**31, n_perm)
    maxes = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_ceiling_one)(blocks, names, y, model_kw, set_key, is3d, n_sub, subfrac, int(sd)) for sd in seeds))
    return {"ceiling_q95": float(np.nanquantile(maxes, 0.95)), "ceiling_max": float(np.nanmax(maxes))}


# ── external: GDPa3 paired bootstrap ─────────────────────────────────────────
def gdpa3_bootstrap(blocks_tr, tr_names, blocks_te, te_names, y_tr, y_te, model_kw,
                    n_boot=1000, seed=0, base=BASE, full=FULL):
    keep = y_te.dropna().index
    mb_, mf_ = make_model(**model_kw), make_model(**model_kw)
    mb_.fit(assemble(blocks_tr, tr_names, base).values, y_tr.values)
    mf_.fit(assemble(blocks_tr, tr_names, full).values, y_tr.values)
    pb = mb_.predict(assemble(blocks_te, keep, base).values)
    pf = mf_.predict(assemble(blocks_te, keep, full).values)
    yv = y_te.loc[keep].values
    rng = np.random.default_rng(seed); n = len(keep); rb, rf, rd = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)                                  # paired: same resample both models
        b, fl = _rho(yv[idx], pb[idx]), _rho(yv[idx], pf[idx])
        rb.append(b); rf.append(fl); rd.append(fl - b)
    q = lambda v: (float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975)))
    return {"n_test": int(n), "rho_base": _rho(yv, pb), "rho_full": _rho(yv, pf),
            "delta": _rho(yv, pf) - _rho(yv, pb), "ci_base": q(rb), "ci_full": q(rf), "ci_delta": q(rd)}


# ── missingness diagnostic [R4] ──────────────────────────────────────────────
def missingness_report(blocks, names, y_tr):
    Xs = StandardScaler().fit_transform(assemble(blocks, names, FULL).values)
    rows = []
    for t in TARGETS:
        miss = y_tr[t].isna().values.astype(int); auc = np.nan
        if 8 <= miss.sum() <= len(miss) - 8:
            # CROSS-VALIDATED AUC of missing ~ features (in-sample would be ~1.0 at p>n; meaningless).
            try:
                p = cross_val_predict(LogisticRegression(max_iter=3000, C=0.05), Xs, miss, cv=5,
                                      method="predict_proba")[:, 1]
                auc = roc_auc_score(miss, p)
            except Exception:
                auc = np.nan
        rows.append({"endpoint": t, "n_present": int((~y_tr[t].isna()).sum()), "n_missing": int(miss.sum()),
                     "missing_rate": round(float(miss.mean()), 3),
                     "missing_vs_features_auc": None if np.isnan(auc) else round(float(auc), 3)})
    return pd.DataFrame(rows)
