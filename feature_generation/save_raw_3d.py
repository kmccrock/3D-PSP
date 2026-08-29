"""
Consolidate the raw 3D surface data (SURFMAP --keep partlists) into ONE portable artifact.
Per structure it stores the surface
particle cloud: unit vectors + per-channel values + residue labels + CDR score.

Usage: python save_raw_3d.py --surfmap_root <03_surfmap> --sap_root <04_surfmap_sap> --out <npz>
Reload:  d = np.load(out, allow_pickle=True); parts = d["particles"]  # array of per-structure dicts
         parts[i] = {"UV":(n,3), "V":(n,5)[elec,KD,stick,SAP,CV], "cdr":(n,), "resnb":(n,), "chain":(n,)}
"""
import argparse
import glob
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_features_3d as E

CHANS = ["electrostatics", "k_d_hydrophobicity", "stickiness", "SAP", "circular_variance"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surfmap_root", required=True)
    ap.add_argument("--sap_root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ids, particles = [], []
    for sd in sorted(glob.glob(f"{args.surfmap_root}/*")):
        if not os.path.isdir(sd) or not glob.glob(f"{sd}/*kyte_doolittle_partlist.out"):
            continue
        stem = os.path.basename(sd)
        d = E.load_structure(sd, f"{args.sap_root}/{stem}_sap")
        V = np.stack([d[c] for c in CHANS], axis=1).astype("float32")
        particles.append({"UV": d["_UV"].astype("float32"), "V": V,
                          "cdr": d["_cdr"].astype("float32"),
                          "resnb": d["_resnb"].astype("int32"), "chain": d["_chain"]})
        ids.append(stem.split("_imgt")[0])
    np.savez_compressed(args.out, ids=np.array(ids, dtype=object),
                        particles=np.array(particles, dtype=object),
                        channels=np.array(CHANS, dtype=object))
    npart = [p["UV"].shape[0] for p in particles]
    print(f"Wrote {args.out}: {len(ids)} structures, "
          f"{sum(npart)} particles total (mean {np.mean(npart):.0f}/structure)")


if __name__ == "__main__":
    main()
