"""
Channel correlation / redundancy analysis for 3D-PSP surface-property maps.

This is the DECISION-SUPPORT code behind the channel-selection choices recorded in
manuscript/outline.md (§3 channel set; §8e circular-variance role):

  - Drop Wimley-White  : near-duplicate of stickiness (a second hydrophobicity scale)
  - Keep KD + stickiness: correlated but distinct enough to give meaningful charge x greasy pairs
  - Circular variance is NOT redundant with the chemical channels -> its own geometric axis,
    kept for within-channel geometric features only (out of cross-channel co-localization)

What it computes, at the PIXEL level and PER-STRUCTURE DEMEANED (so we measure the
WITHIN-surface spatial relationships that cross-channel co-localization actually depends on,
not between-structure level differences):

  1. |Pearson r| matrix among all property channels
  2. Multiple R^2 of each channel regressed on the others (redundancy of representation)

A channel with high R^2 on the others is redundant; low R^2 => it carries unique information.

Run in the feature-gen container (numpy available):
  docker run --rm -v <data>:/data -v <repo>/analysis:/analysis \
    --entrypoint python psp-featuregen \
    /analysis/channel_correlations.py --npz /data/out_90deg/multichannel_dataset.npz \
    --out_csv /data/qc/channel_corr.csv

Reference results (3-PDB smoke test, 90deg, N=4644 within-surface px):
  |r|:  KD-stick 0.72, KD-SAP 0.53, stick-SAP 0.41 (greasy bundle);
        electrostatics ~orthogonal to all (|r|<=0.09); CV ~orthogonal to all.
  R^2 of CV on (elec,KD,stick,SAP) = 0.066  => CV ~93% unique.
"""
import argparse
import numpy as np

# non-region property channels, in display order
PROPERTY_CHANNELS = [
    "electrostatics", "k_d_hydrophobicity", "w_w_hydrophobicity",
    "stickiness", "SAP", "circular_variance",
]
SHORT = {"electrostatics": "elec", "k_d_hydrophobicity": "KD", "w_w_hydrophobicity": "WW",
         "stickiness": "stick", "SAP": "SAP", "circular_variance": "CV"}


def load(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return d["X"], list(d["channel_names"]), list(d["ids"])


def within_surface_columns(X, chan_names, channels):
    """channel -> concatenated per-structure-demeaned valid-pixel values (common valid mask)."""
    idx = {c: chan_names.index(c) for c in channels if c in chan_names}
    cols = {c: [] for c in idx}
    for si in range(X.shape[0]):
        valid, maps = None, {}
        for c, ci in idx.items():
            m = X[si, :, :, ci]; maps[c] = m
            v = ~np.isnan(m)
            valid = v if valid is None else (valid & v)
        for c in idx:
            vals = maps[c][valid]
            cols[c].append(vals - vals.mean())          # within-structure demeaning
    return {c: np.concatenate(v) for c, v in cols.items()}, list(idx.keys())


def multiple_r2(cols, target, predictors):
    Y = cols[target]
    A = np.column_stack([cols[c] for c in predictors])
    beta, *_ = np.linalg.lstsq(A, Y, rcond=None)
    resid = Y - A @ beta
    return 1.0 - (resid @ resid) / (Y @ Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="multichannel_dataset.npz")
    ap.add_argument("--out_csv", default=None, help="optional path to save the |r| matrix CSV")
    args = ap.parse_args()

    X, chan_names, ids = load(args.npz)
    print(f"Loaded {X.shape[0]} structures; channels present: {chan_names}")
    channels = [c for c in PROPERTY_CHANNELS if c in chan_names]
    cols, channels = within_surface_columns(X, chan_names, channels)
    npix = len(next(iter(cols.values())))
    print(f"Within-surface pixels pooled (per-structure demeaned): {npix}\n")

    C = np.corrcoef(np.column_stack([cols[c] for c in channels]).T)
    print("Pixel-level Pearson r matrix (within-surface, pooled):")
    print("        " + " ".join(f"{SHORT.get(c, c):>6s}" for c in channels))
    for i, c in enumerate(channels):
        print(f"{SHORT.get(c, c):>6s}  " + " ".join(f"{C[i, j]:6.2f}" for j in range(len(channels))))

    print("\nMultiple R^2 of each channel on the others (redundancy of representation):")
    for c in channels:
        r2 = multiple_r2(cols, c, [o for o in channels if o != c])
        flag = "REDUNDANT" if r2 > 0.6 else ("partly" if r2 > 0.3 else "UNIQUE")
        print(f"  {SHORT.get(c, c):>6s}: R2 = {r2:.3f}  ({flag})")

    if args.out_csv:
        import csv
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([""] + [SHORT.get(c, c) for c in channels])
            for i, c in enumerate(channels):
                w.writerow([SHORT.get(c, c)] + [f"{C[i, j]:.4f}" for j in range(len(channels))])
        print(f"\nWrote {args.out_csv}")


if __name__ == "__main__":
    main()
