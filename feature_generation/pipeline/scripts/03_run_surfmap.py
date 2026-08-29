"""
Stage 3 / 4b: SURFMAP surface property mapping.

Runs surfmap (native, no --docker flag) on every PDB in input_dir.
Each PDB gets its own output subdirectory inside output_dir.

Usage:
    python 03_run_surfmap.py \
        --input_dir  /work/02_aligned \
        --output_dir /work/03_surfmap \
        --properties kyte_doolittle,wimley_white,stickiness,circular_variance,electrostatics,bfactor

Note: SURFMAP/MSMS fails when the -d output path is too long. We work around this
by running SURFMAP into a short /tmp directory then moving results to the real output.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

def run_surfmap_one(pdb_path: Path, output_dir: Path, properties: list[str]) -> bool:
    pdb_stem = pdb_path.stem
    sample_out = output_dir / pdb_stem
    sample_out.mkdir(parents=True, exist_ok=True)

    ok = True
    for prop in properties:
        # Use a short /tmp path — MSMS fails silently with long output paths.
        with tempfile.TemporaryDirectory(prefix="sm_") as tmp_dir:
            tmp_prop_out = Path(tmp_dir) / prop
            tmp_prop_out.mkdir()
            cmd = [
                "surfmap",
                "-pdb", str(pdb_path),
                "-tomap", prop,
                "-d", str(tmp_prop_out),
                "--keep",                 # preserve the raw surface particle list (for 3D features)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"  [ERROR] surfmap failed for {pdb_path.name} | {prop}")
                print(f"    stderr: {result.stderr}")
                ok = False
            else:
                # Copy smoothed_matrices from tmp to real output location.
                sm_src = tmp_prop_out / "smoothed_matrices"
                if sm_src.is_dir():
                    sm_dst = sample_out / "smoothed_matrices"
                    sm_dst.mkdir(exist_ok=True)
                    for f in sm_src.iterdir():
                        dest = sm_dst / f.name
                        if dest.exists():
                            dest.unlink()
                        shutil.copy2(str(f), str(dest))
                # keep the raw surface particle list (phi,theta,value,resnb,restype,chain) for 3D features
                for pl in tmp_prop_out.glob("*partlist.out"):
                    shutil.copy2(str(pl), str(sample_out / pl.name))

    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir",  required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--properties", default="kyte_doolittle,wimley_white,stickiness,"
                                                 "circular_variance,electrostatics,bfactor",
                        help="Comma-separated list of SURFMAP property names")
    args = parser.parse_args()

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    properties = [p.strip() for p in args.properties.split(",") if p.strip()]

    pdb_files = sorted(input_dir.glob("*.pdb"))
    if not pdb_files:
        sys.exit(f"[ERROR] No .pdb files found in {input_dir}")

    print(f"Running SURFMAP on {len(pdb_files)} PDB(s)  |  properties: {properties}")
    print(f"Output: {output_dir}\n")

    n_ok = 0
    for pdb in pdb_files:
        print(f"  {pdb.name} ...", end=" ", flush=True)
        ok = run_surfmap_one(pdb, output_dir, properties)
        if ok:
            print("OK")
            n_ok += 1
        else:
            print("FAILED")

    print(f"\nDone: {n_ok}/{len(pdb_files)} succeeded.")
    if n_ok < len(pdb_files):
        sys.exit(1)


if __name__ == "__main__":
    main()
