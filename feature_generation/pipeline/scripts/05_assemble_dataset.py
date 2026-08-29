"""
Stage 5: Assemble multichannel NPZ dataset.

Reads SURFMAP smoothed matrices for 6 biophysical channels (main run) and
1 SAP channel (bfactor from SAP PDB run), stacks into (N, 36, 72, 7) NPZ.

Usage:
    python 05_assemble_dataset.py \
        --surfmap_main_dir /work/03_surfmap \
        --surfmap_sap_dir  /work/04_surfmap_sap \
        --output_path      /data/output/multichannel_dataset.npz
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Channel name -> suffix after 5th underscore in smoothed-matrix filename
MAIN_CHANNEL_FILES = {
    "cdr":                  "bfactor_smoothed_matrix.txt",
    "k_d_hydrophobicity":   "kyte_doolittle_smoothed_matrix.txt",
    "w_w_hydrophobicity":   "wimley_white_smoothed_matrix.txt",
    "stickiness":           "stickiness_smoothed_matrix.txt",
    "circular_variance":    "circular_variance_smoothed_matrix.txt",
    "electrostatics":       "electrostatics_smoothed_matrix.txt",
}
CHANNEL_ORDER = list(MAIN_CHANNEL_FILES.keys()) + ["SAP"]


def sample_id_from_folder(name: str) -> str:
    return name.split("_", 1)[0]


def _suffix_after_nth_underscore(filename: str, n: int = 5) -> str:
    parts = filename.split("_", n)
    return parts[n] if len(parts) > n else filename


def read_smoothed_matrix(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns absc_axis, ord_axis, grid (H×W, rotated-left so rows=36, cols=72)."""
    try:
        df = pd.read_csv(path, sep="\t", engine="python")
        if df.shape[1] == 1:
            raise ValueError
    except Exception:
        df = pd.read_csv(path, sep=r"\s+", engine="python")

    df.columns = [c.strip() for c in df.columns]
    df["svalue"] = pd.to_numeric(df["svalue"], errors="coerce")
    df.loc[~np.isfinite(df["svalue"].to_numpy()), "svalue"] = np.nan

    absc_axis = np.sort(df["absc"].unique())
    ord_axis  = np.sort(df["ord"].unique())

    val = df.pivot(index="absc", columns="ord", values="svalue") \
            .reindex(index=absc_axis, columns=ord_axis) \
            .to_numpy(dtype=float)

    val_rot = np.rot90(val, k=1)   # (len_ord, len_absc) = (36, 72) after rotation
    return absc_axis, ord_axis, val_rot


def find_file_by_suffix(folder: Path, wanted_suffix: str) -> Optional[Path]:
    for f in folder.iterdir():
        if _suffix_after_nth_underscore(f.name, 5) == wanted_suffix:
            return f
    return None


def find_sap_bfactor_file(sm_dir: Path) -> Optional[Path]:
    """SAP folder has a single bfactor file; the suffix split won't match at n=5 due to _sap_ infix."""
    candidates = sorted(sm_dir.glob("*bfactor_smoothed_matrix.txt"))
    return candidates[0] if candidates else None


def assemble_main_sample(sm_dir: Path) -> Tuple[str, np.ndarray]:
    sid = sample_id_from_folder(sm_dir.parent.name)
    grids: List[np.ndarray] = []
    ref_absc = ref_ord = None

    for ch_name, suffix in MAIN_CHANNEL_FILES.items():
        fpath = find_file_by_suffix(sm_dir, suffix)
        if fpath is None:
            raise FileNotFoundError(f"Missing channel '{ch_name}' (suffix '{suffix}') in {sm_dir}")
        absc, ord_, grid = read_smoothed_matrix(fpath)
        if ref_absc is None:
            ref_absc, ref_ord = absc, ord_
        grids.append(grid)

    data = np.stack(grids, axis=-1).astype(np.float32)  # (36, 72, 6)
    return sid, data


def load_sap_channel(sm_dir: Path) -> np.ndarray:
    fpath = find_sap_bfactor_file(sm_dir)
    if fpath is None:
        raise FileNotFoundError(f"No bfactor file found in {sm_dir}")
    _, _, grid = read_smoothed_matrix(fpath)
    return grid.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surfmap_main_dir", required=True)
    parser.add_argument("--surfmap_sap_dir",  required=True)
    parser.add_argument("--output_path",      required=True)
    args = parser.parse_args()

    main_dir  = Path(args.surfmap_main_dir)
    sap_dir   = Path(args.surfmap_sap_dir)
    out_path  = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Load main dataset (6 channels) ──────────────────────────────────────
    main_samples: Dict[str, np.ndarray] = {}
    for sample_dir in sorted(p for p in main_dir.iterdir() if p.is_dir()):
        sm = sample_dir / "smoothed_matrices"
        if not sm.is_dir():
            print(f"  [SKIP] {sample_dir.name}: no smoothed_matrices/")
            continue
        try:
            sid, data = assemble_main_sample(sm)
            main_samples[sid] = data
            print(f"  main ✓  {sid}  shape={data.shape}")
        except Exception as e:
            print(f"  main ✗  {sample_dir.name}: {e}")

    if not main_samples:
        sys.exit("[ERROR] No main samples loaded.")

    # ── Load SAP channels (bfactor) ──────────────────────────────────────────
    sap_samples: Dict[str, np.ndarray] = {}
    for sample_dir in sorted(p for p in sap_dir.iterdir() if p.is_dir()):
        sm = sample_dir / "smoothed_matrices"
        if not sm.is_dir():
            continue
        sid = sample_id_from_folder(sample_dir.name)
        try:
            grid = load_sap_channel(sm)
            sap_samples[sid] = grid
        except Exception as e:
            print(f"  sap  ✗  {sample_dir.name}: {e}")

    print(f"\nMain samples: {len(main_samples)},  SAP samples: {len(sap_samples)}")

    # ── Merge ────────────────────────────────────────────────────────────────
    ids_in_common = sorted(set(main_samples) & set(sap_samples))
    missing_sap   = sorted(set(main_samples) - set(sap_samples))
    if missing_sap:
        print(f"[WARNING] {len(missing_sap)} samples missing SAP — will use NaN: {missing_sap[:5]}")

    ids = sorted(main_samples.keys())
    H, W = next(iter(main_samples.values())).shape[:2]

    X_list = []
    for sid in ids:
        main_data = main_samples[sid]   # (H, W, 6)
        if sid in sap_samples:
            sap_ch = sap_samples[sid][..., np.newaxis]  # (H, W, 1)
        else:
            sap_ch = np.full((H, W, 1), np.nan, dtype=np.float32)
        X_list.append(np.concatenate([main_data, sap_ch], axis=-1))  # (H, W, 7)

    X = np.stack(X_list, axis=0)  # (N, H, W, 7)
    print(f"\nFinal array shape: {X.shape}")
    print(f"Channels: {CHANNEL_ORDER}")

    np.savez_compressed(
        str(out_path),
        X=X,
        ids=np.array(ids, dtype=object),
        channel_names=np.array(CHANNEL_ORDER, dtype=object),
    )
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
