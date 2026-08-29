"""
Stage 6: Image manipulation — derive 32-channel array from 7-channel input.

Applies 25 masking operations to produce derived channels,
matching image_manipulation_modular_transform_v4.ipynb exactly.

Input channels (7):
    0  cdr                  CDR soft mask (0=FR, 0.5=CDR1/2, 1.0=CDR3)
    1  k_d_hydrophobicity   Kyte-Doolittle
    2  w_w_hydrophobicity   Wimley-White
    3  stickiness
    4  circular_variance
    5  electrostatics
    6  SAP

Output channels (32): 7 base + 5 exposed + 4 pos + 4 neg + 6 cdr + 6 cdr3

Usage:
    python 06_manipulate_images.py \
        --input_path  /data/output/multichannel_dataset.npz \
        --output_path /data/output/multichannel_dataset_manipulated.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

# Masking thresholds (from config / original notebook)
EXPOSE_THRESHOLD   = 0.55   # circular_variance <= this = "exposed"
POS_CHARGE_THRESH  = 1.0    # electrostatics >= this
NEG_CHARGE_THRESH  = -1.0   # electrostatics <= this
CDR_THRESHOLD      = 0.1    # cdr >= this (CDR1/2/3 mask)
CDR3_THRESHOLD     = 0.6    # cdr >= this (CDR3-only mask)


def mask_channel(src: np.ndarray, mask_ch: np.ndarray,
                 threshold: float, keep_ge: bool,
                 fill: float = 0.0) -> np.ndarray:
    """Apply a binary mask; fill non-mask pixels with `fill`."""
    if keep_ge:
        binary = mask_ch >= threshold
    else:
        binary = mask_ch <= threshold
    return np.where(binary, src, fill).astype(np.float32)


def manipulate(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """
    X: (N, H, W, 7)
    Returns: (N, H, W, 32), channel_names
    """
    N, H, W, C = X.shape
    assert C == 7, f"Expected 7 input channels, got {C}"

    cdr      = X[..., 0]
    kd       = X[..., 1]
    ww       = X[..., 2]
    stick    = X[..., 3]
    cv       = X[..., 4]
    elec     = X[..., 5]
    sap      = X[..., 6]

    channels: list[np.ndarray] = list(X[..., i] for i in range(7))
    names = [
        "cdr", "k_d_hydrophobicity", "w_w_hydrophobicity",
        "stickiness", "circular_variance", "electrostatics", "SAP",
    ]

    # ── exposed_* (masked by circular_variance <= 0.55) ──────────────────────
    for src, name in [(kd, "exposed_k_d_hydrophobicity"),
                      (ww, "exposed_w_w_hydrophobicity"),
                      (elec, "exposed_electrostatics"),
                      (stick, "exposed_stickiness"),
                      (sap, "exposed_SAP")]:
        channels.append(mask_channel(src, cv, EXPOSE_THRESHOLD, keep_ge=False))
        names.append(name)

    # ── pos_* (masked by electrostatics >= 1.0) ──────────────────────────────
    for src, name in [(kd, "pos_k_d_hydrophobicity"),
                      (ww, "pos_w_w_hydrophobicity"),
                      (stick, "pos_stickiness"),
                      (sap, "pos_SAP")]:
        channels.append(mask_channel(src, elec, POS_CHARGE_THRESH, keep_ge=True))
        names.append(name)

    # ── neg_* (masked by electrostatics <= -1.0) ─────────────────────────────
    for src, name in [(kd, "neg_k_d_hydrophobicity"),
                      (ww, "neg_w_w_hydrophobicity"),
                      (stick, "neg_stickiness"),
                      (sap, "neg_SAP")]:
        channels.append(mask_channel(src, elec, NEG_CHARGE_THRESH, keep_ge=False))
        names.append(name)

    # ── cdr_* (masked by cdr >= 0.1) ─────────────────────────────────────────
    for src, name in [(kd, "cdr_k_d_hydrophobicity"),
                      (ww, "cdr_w_w_hydrophobicity"),
                      (stick, "cdr_stickiness"),
                      (elec, "cdr_electrostatics"),
                      (cv, "cdr_circular_variance"),
                      (sap, "cdr_SAP")]:
        channels.append(mask_channel(src, cdr, CDR_THRESHOLD, keep_ge=True))
        names.append(name)

    # ── cdr3_* (masked by cdr >= 0.6) ────────────────────────────────────────
    for src, name in [(kd, "cdr3_k_d_hydrophobicity"),
                      (ww, "cdr3_w_w_hydrophobicity"),
                      (stick, "cdr3_stickiness"),
                      (elec, "cdr3_electrostatics"),
                      (cv, "cdr3_circular_variance"),
                      (sap, "cdr3_SAP")]:
        channels.append(mask_channel(src, cdr, CDR3_THRESHOLD, keep_ge=True))
        names.append(name)

    X_out = np.stack(channels, axis=-1)  # (N, H, W, 32)
    assert X_out.shape[-1] == 32, f"Expected 32 channels, got {X_out.shape[-1]}"
    return X_out, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path",  required=True)
    parser.add_argument("--output_path", required=True)
    args = parser.parse_args()

    in_path  = Path(args.input_path)
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        sys.exit(f"[ERROR] Input not found: {in_path}")

    data = np.load(str(in_path), allow_pickle=True)
    X    = np.asarray(data["X"], dtype=np.float32)
    print(f"Input shape: {X.shape}")

    X_out, ch_names = manipulate(X)
    print(f"Output shape: {X_out.shape}")
    print(f"Channels: {ch_names}")

    save_dict = {k: data[k] for k in data.files}
    save_dict["X"]             = X_out
    save_dict["channel_names"] = np.array(ch_names, dtype=object)

    np.savez_compressed(str(out_path), **save_dict)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
