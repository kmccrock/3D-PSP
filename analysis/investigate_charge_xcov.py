"""
Investigate: why is charge×KD xcov ~ charge×SAP xcov (r=0.989)? And the 1-D charge finding.

Hypothesis: xcov centered at scale-0 => mean(phi*greasy) = mean(phi)*mean(greasy) + cov(phi,greasy).
The product-of-means term dominates (charge level varies a lot; greasy surface-mean is stable),
so both xcov's ~ elec_mean, independent of which greasy channel. The TRUE co-localization is the
mean-centered covariance, which should differ between KD and SAP.
"""
import numpy as np

d = np.load("/data/out_90deg/multichannel_dataset.npz", allow_pickle=True)
X = d["X"]; ids = np.array([str(i) for i in d["ids"]]); ch = list(d["channel_names"])
ci = {c: ch.index(c) for c in ch}
g1 = ~np.char.startswith(ids, "P907-")

def per_struct(fn):
    out = []
    for i in range(len(ids)):
        phi = X[i, :, :, ci["electrostatics"]]; KD = X[i, :, :, ci["k_d_hydrophobicity"]]
        SAP = X[i, :, :, ci["SAP"]]
        v = ~np.isnan(phi)
        out.append(fn(phi[v], KD[v], SAP[v]))
    return np.array(out)

phibar = per_struct(lambda p, k, s: p.mean())
KDbar  = per_struct(lambda p, k, s: k.mean())
SAPbar = per_struct(lambda p, k, s: s.mean())
xcov0_KD  = per_struct(lambda p, k, s: np.mean(p * k))          # scale-0 (current)
xcov0_SAP = per_struct(lambda p, k, s: np.mean(p * s))
cov_KD  = per_struct(lambda p, k, s: np.mean((p - p.mean()) * (k - k.mean())))  # mean-centered
cov_SAP = per_struct(lambda p, k, s: np.mean((p - p.mean()) * (s - s.mean())))
pear_KD  = per_struct(lambda p, k, s: np.corrcoef(p, k)[0, 1])
pear_SAP = per_struct(lambda p, k, s: np.corrcoef(p, s)[0, 1])
prodmean_KD  = phibar * KDbar
prodmean_SAP = phibar * SAPbar

def r(a, b):
    a, b = a[g1], b[g1]
    return np.corrcoef(a, b)[0, 1]

print("GDPa1 n =", g1.sum())
print("\n--- surface-mean variability (why the product term dominates) ---")
print(f"  phi_bar (charge level):  mean={phibar[g1].mean():+.3f}  std={phibar[g1].std():.3f}  (VARIES)")
print(f"  KD_bar:                  mean={KDbar[g1].mean():+.3f}  std={KDbar[g1].std():.3f}  (stable)")
print(f"  SAP_bar:                 mean={SAPbar[g1].mean():+.3f}  std={SAPbar[g1].std():.3f}  (stable)")

print("\n--- CURRENT scale-0 xcov: dominated by product-of-means? ---")
print(f"  r(xcov0_KD, xcov0_SAP)          = {r(xcov0_KD, xcov0_SAP):.3f}   <- the 0.989 puzzle")
print(f"  r(xcov0_KD, elec_mean=phi_bar)  = {r(xcov0_KD, phibar):.3f}")
print(f"  r(xcov0_KD, prodmean_KD)        = {r(xcov0_KD, prodmean_KD):.3f}   (phi_bar*KD_bar term)")
print(f"  r(xcov0_SAP, prodmean_SAP)      = {r(xcov0_SAP, prodmean_SAP):.3f}")

print("\n--- TRUE co-localization (mean-centered) DECOUPLES KD from SAP ---")
print(f"  r(cov_KD, cov_SAP)              = {r(cov_KD, cov_SAP):.3f}   <- should be MUCH lower")
print(f"  r(pear_KD, pear_SAP)            = {r(pear_KD, pear_SAP):.3f}")
print(f"  r(cov_KD, phi_bar)             = {r(cov_KD, phibar):.3f}   (co-loc NOT driven by charge level)")
print(f"  r(cov_KD, xcov0_KD)            = {r(cov_KD, xcov0_KD):.3f}   (covariance vs scale-0 xcov)")

print("\nCONCLUSION: if r(xcov0_KD,xcov0_SAP)~0.99 but r(cov_KD,cov_SAP) is much lower,")
print("the scale-0 xcov is a re-expression of charge level, NOT co-localization. Fix = mean-centered.")
