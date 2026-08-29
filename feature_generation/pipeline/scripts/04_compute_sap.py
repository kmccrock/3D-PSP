"""
Stage 4a: Spatial Aggregation Propensity (SAP) computation.

Implements Chennamsetty et al., PNAS 2009.
Writes per-residue SAP score into B-factor column of every atom,
producing *_sap.pdb files ready for SURFMAP projection.

Usage:
    python 04_compute_sap.py --input_dir /work/02_aligned --output_dir /work/04_sap_pdbs
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from Bio.PDB import PDBParser, PDBIO, ShrakeRupley

warnings.filterwarnings("ignore")

HYDROPHOBICITY = {
    "ALA":  0.250, "ARG": -1.760, "ASN": -0.640, "ASP": -0.720,
    "CYS":  0.040, "GLN": -0.690, "GLU": -0.620, "GLY":  0.160,
    "HIS": -0.400, "ILE":  0.730, "LEU":  0.530, "LYS": -1.100,
    "MET":  0.260, "PHE":  0.610, "PRO": -0.070, "SER": -0.260,
    "THR": -0.180, "TRP":  0.370, "TYR":  0.020, "VAL":  0.540,
}

MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0,
    "CYS": 167.0, "GLN": 225.0, "GLU": 223.0, "GLY": 104.0,
    "HIS": 224.0, "ILE": 197.0, "LEU": 201.0, "LYS": 236.0,
    "MET": 224.0, "PHE": 240.0, "PRO": 159.0, "SER": 155.0,
    "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

STANDARD_AA = set(HYDROPHOBICITY)


def _standard_residues(model):
    for chain in model:
        for res in chain:
            if res.id[0] == " " and res.get_resname().strip() in STANDARD_AA:
                yield res


def compute_sap(pdb_path: Path, radius: float = 5.0) -> tuple:
    parser    = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", str(pdb_path))
    model     = structure[0]

    residues = list(_standard_residues(model))
    if not residues:
        raise ValueError(f"No standard residues in {pdb_path}")

    sr = ShrakeRupley()
    sr.compute(model, level="R")

    coords_list, res_idx_list = [], []
    for idx, res in enumerate(residues):
        for atom in res:
            if atom.element != "H":
                coords_list.append(atom.coord.copy())
                res_idx_list.append(idx)

    coords  = np.asarray(coords_list, dtype=np.float64)
    res_idx = np.asarray(res_idx_list, dtype=np.intp)
    tree    = cKDTree(coords)

    n = len(residues)
    frac_hydro = np.zeros(n)
    for i, res in enumerate(residues):
        rn      = res.get_resname().strip()
        sasa    = getattr(res, "sasa", 0.0)
        max_asa = MAX_ASA.get(rn, 0.0)
        hydro   = HYDROPHOBICITY.get(rn, 0.0)
        if max_asa > 0:
            frac_hydro[i] = (sasa / max_asa) * hydro

    sap_scores = np.zeros(n)
    for i in range(n):
        atom_mask       = np.where(res_idx == i)[0]
        neighbour_atoms = set()
        for ai in atom_mask:
            neighbour_atoms.update(tree.query_ball_point(coords[ai], radius))
        neighbour_res   = np.unique(res_idx[list(neighbour_atoms)])
        sap_scores[i]   = frac_hydro[neighbour_res].sum()

    for i, res in enumerate(residues):
        for atom in res:
            atom.set_bfactor(round(float(sap_scores[i]), 2))

    return structure, sap_scores, residues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir",  required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--radius", type=float, default=5.0, help="SAP patch radius in Å")
    args = parser.parse_args()

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdb_files = sorted(input_dir.glob("*.pdb"))
    if not pdb_files:
        sys.exit(f"[ERROR] No .pdb files found in {input_dir}")

    print(f"Computing SAP for {len(pdb_files)} PDB(s)  |  radius={args.radius} Å")
    n_ok = 0
    for pdb_file in pdb_files:
        out_file = output_dir / f"{pdb_file.stem}_sap.pdb"
        try:
            structure, sap, residues = compute_sap(pdb_file, radius=args.radius)
            io = PDBIO()
            io.set_structure(structure)
            io.save(str(out_file))
            print(f"  ✓  {pdb_file.name}  ->  {out_file.name}  "
                  f"[{len(residues)} res, SAP {sap.min():.3f}…{sap.max():.3f}]")
            n_ok += 1
        except Exception as e:
            print(f"  ✗  {pdb_file.name}  ERROR: {e}")

    print(f"\nDone: {n_ok}/{len(pdb_files)} succeeded.")
    if n_ok < len(pdb_files):
        sys.exit(1)


if __name__ == "__main__":
    main()
