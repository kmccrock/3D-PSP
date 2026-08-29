"""Effective dimensionality of the frozen 3D-PSP feature set on GDPa1."""
import numpy as np

d = np.load("/data/out_90deg/features_3d.npz", allow_pickle=True)
n = [str(x) for x in d["feature_names"]]
ids = np.array([str(i) for i in d["ids"]])
frozen = [l.strip() for l in open("/fg/frozen_feature_list.txt")
          if l.strip() and not l.startswith("#")]
g1 = ~np.char.startswith(ids, "P907-")
idx = [n.index(f) for f in frozen if f in n]
X = d["X"][g1][:, idx]
sd = X.std(0)
keep = sd > 1e-9
X = X[:, keep]
sd = sd[keep]
Xs = (X - X.mean(0)) / sd
C = np.corrcoef(Xs.T)
ev = np.sort(np.linalg.eigvalsh(C))[::-1]
ev = ev[ev > 1e-10]
pr = (ev.sum() ** 2) / (ev ** 2).sum()          # participation ratio
cum = np.cumsum(ev) / ev.sum()
n90 = int(np.searchsorted(cum, 0.90) + 1)
n95 = int(np.searchsorted(cum, 0.95) + 1)
print(f"GDPa1 n={g1.sum()}   frozen features (nonzero var): {X.shape[1]} / {len(frozen)}")
zero = [frozen[i] for i in range(len(frozen)) if not keep[i]]
if zero:
    print(f"  near-constant (dropped from analysis): {zero}")
print(f"\nEFFECTIVE DIMENSIONALITY:")
print(f"  participation ratio          = {pr:.1f}")
print(f"  PCs for 90% variance         = {n90}")
print(f"  PCs for 95% variance         = {n95}")
print(f"  nominal feature count        = {X.shape[1]}")
print(f"  top-10 eigenvalues           = {np.round(ev[:10], 2)}")
