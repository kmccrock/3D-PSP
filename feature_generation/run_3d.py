"""
Reproducible 3D pipeline entrypoint (baked into the Docker image).
From raw Fv PDBs -> ANARCI numbering -> Bio3D alignment -> SURFMAP (--keep, 3D surface particles)
-> SAP -> consolidated raw 3D data -> 3D surface-graph features.

Outputs (in --output):
  surface_particles_3d.npz   raw 3D surface data (particle cloud + channels + residues)
  features_3d.npz            the 3D surface-graph feature matrix

Usage:
  docker run --rm -v <host_data>:/data psp-featuregen --input /data/pdbs --output /data/out
"""
import argparse
import glob
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description="3D surface-property feature pipeline")
    ap.add_argument("--input", required=True, help="dir of raw Fv PDB files (H+L)")
    ap.add_argument("--output", required=True, help="output dir")
    args = ap.parse_args()

    # Stages 1-4: ANARCI numbering, Bio3D alignment, SURFMAP (--keep), SAP.
    subprocess.run([sys.executable, "/pipeline/run_pipeline.py",
                    "--input", args.input, "--output", args.output, "--only", "1,2,3,4"],
                   check=True)

    sm = glob.glob(os.path.join(args.output, "**", "work", "03_surfmap"), recursive=True)
    sap = glob.glob(os.path.join(args.output, "**", "work", "04_surfmap_sap"), recursive=True)
    if not sm:
        sys.exit("[run_3d] no 03_surfmap output found")
    sm, sap = sm[0], (sap[0] if sap else sm[0])

    subprocess.run([sys.executable, "/pipeline/save_raw_3d.py", "--surfmap_root", sm,
                    "--sap_root", sap, "--out", os.path.join(args.output, "surface_particles_3d.npz")],
                   check=True)
    subprocess.run([sys.executable, "/pipeline/extract_features_3d.py", "--surfmap_root", sm,
                    "--sap_root", sap, "--out", os.path.join(args.output, "features_3d.npz")],
                   check=True)
    print(f"[run_3d] DONE -> {os.path.join(args.output, 'features_3d.npz')}")


if __name__ == "__main__":
    main()
