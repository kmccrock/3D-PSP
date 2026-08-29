"""
Dig into the within-channel redundancy structure of the charge and hydrophobicity
feature groups (GDPa1). Goal: find the genuinely-independent axes so we prune the
redundant magnitude features but keep the distinct dimensions.

For each group: greedy-cluster features at |r| >= T (representative = first), so each
printed cluster is a set of near-duplicates; singletons are independent axes.
"""
import numpy as np
import pandas as pd

T = 0.85
d = np.load("/data/out_90deg/features_3d.npz", allow_pickle=True)
names = [str(n) for n in d["feature_names"]]
ids = np.array([str(i) for i in d["ids"]])
g1 = ~np.char.startswith(ids, "P907-")
df = pd.DataFrame(d["X"][g1], columns=names)


def cluster(feats):
    feats = [f for f in feats if f in df.columns and df[f].std() > 1e-9]
    C = df[feats].corr().abs()
    unassigned = list(feats)
    clusters = []
    while unassigned:
        rep = unassigned[0]
        grp = [f for f in unassigned if C.loc[rep, f] >= T]
        clusters.append((rep, grp))
        unassigned = [f for f in unassigned if f not in grp]
    return clusters, C


def show(title, feats):
    print(f"\n{'='*70}\n{title}\n{'='*70}")
    clusters, C = cluster(feats)
    print(f"{len(feats)} features -> {len(clusters)} independent groups (|r|>={T}):")
    for rep, grp in clusters:
        if len(grp) == 1:
            print(f"  [independent]  {rep}")
        else:
            print(f"  [cluster, keep 1] {rep}")
            for f in grp:
                if f != rep:
                    print(f"        r={C.loc[rep,f]:.2f}  {f}")
    # a few notable cross-group correlations
    return C


charge = [f for f in names if f.startswith("wFv_elec_")]
KD = [f for f in names if f.startswith("wFv_KD_")]
stick = [f for f in names if f.startswith("wFv_stick_")]
SAP = [f for f in names if f.startswith("wFv_SAP_")]

show("CHARGE (whole-Fv)", charge)
show("KD hydrophobicity (whole-Fv)", KD)
show("STICKINESS (whole-Fv)", stick)
show("SAP (whole-Fv)", SAP)

# key question: are pos and neg charge independent? mean vs p05?
print(f"\n{'='*70}\nKEY charge relationships\n{'='*70}")
for a, b in [("wFv_elec_mean", "wFv_elec_p05"), ("wFv_elec_mean", "wFv_elec_p95"),
             ("wFv_elec_p95", "wFv_elec_p05"), ("wFv_elec_pos_areafrac", "wFv_elec_neg_areafrac"),
             ("wFv_elec_dipole_angdist", "wFv_elec_mean"), ("wFv_elec_pos_npatch", "wFv_elec_pos_areafrac")]:
    print(f"  r={df[a].corr(df[b]):+.2f}   {a}  ~  {b}")
