"""
Antibody Feature Generation Pipeline Orchestrator

Scans --input recursively for directories containing .pdb files.
Each such directory is an independent batch processed through all 7 stages.
Output mirrors the input directory structure under --output.

Usage:
    python run_pipeline.py --input /data/input --output /data/output
    python run_pipeline.py --input /data/input --output /data/output --start_from 3
    python run_pipeline.py --input /data/input --output /data/output --only 6,7

Stages:
    1  ANARCI IMGT numbering  (R)
    2  Bio3D structural alignment  (R)
    3  SURFMAP surface mapping — 6 channels  (surfmap CLI)
    4  SAP computation + SURFMAP for SAP channel  (Python + surfmap CLI)
    5  Assemble dataset NPZ  (Python)
    6  Image manipulation → 32-channel NPZ  (Python)
    7  Feature extraction  (Python)

Output per batch:
    {output}/{relative_batch_path}/multichannel_dataset.npz
    {output}/{relative_batch_path}/multichannel_dataset_manipulated.npz
    {output}/{relative_batch_path}/protein_features.npz
    {output}/{relative_batch_path}/work/         (intermediate files)

Log file:
    {output}/pipeline_run_{timestamp}.log
"""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


SCRIPTS = Path("/pipeline/scripts")


# ── Logging ──────────────────────────────────────────────────────────────────

class Logger:
    """Writes timestamped lines to both stdout and a log file."""

    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(log_path, "w", encoding="utf-8")
        self.path = log_path

    def _write(self, line: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        out = f"[{ts}] {line}"
        print(out)
        self._f.write(out + "\n")
        self._f.flush()

    def info(self, msg):  self._write(msg)
    def error(self, msg): self._write(f"ERROR: {msg}")
    def warn(self, msg):  self._write(f"WARN:  {msg}")

    def run(self, cmd: list) -> tuple[int, list[str]]:
        """Run cmd, stream stdout+stderr to console and log. Returns (returncode, lines)."""
        cmd_str = " ".join(str(c) for c in cmd)
        sep = "=" * 60
        for line in (sep, f"  {cmd_str}", sep):
            print(line)
            self._f.write(line + "\n")
        self._f.flush()

        proc = subprocess.Popen(
            [str(c) for c in cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lines = []
        for raw in proc.stdout:
            raw = raw.rstrip()
            print(raw)
            self._f.write(raw + "\n")
            lines.append(raw)
        proc.wait()
        self._f.flush()
        return proc.returncode, lines

    def close(self):
        self._f.close()


# ── Batch discovery ───────────────────────────────────────────────────────────

def find_pdb_batches(root: Path) -> list[Path]:
    """Return sorted dirs (under root, or root itself) that contain ≥1 .pdb file."""
    batches = []
    if list(root.glob("*.pdb")):
        batches.append(root)
    for d in sorted(root.rglob("*")):
        if d.is_dir() and list(d.glob("*.pdb")):
            batches.append(d)
    return batches


def mirror(src: Path, src_root: Path, dst_root: Path) -> Path:
    return dst_root / src.relative_to(src_root)


# ── Single-batch pipeline ─────────────────────────────────────────────────────

def run_batch(
    batch_input: Path,
    batch_output: Path,
    stages: set,
    log: Logger,
) -> bool:
    pdbs = list(batch_input.glob("*.pdb"))
    log.info(f"")
    log.info(f"{'─'*60}")
    log.info(f"BATCH: {batch_input}")
    log.info(f"  PDBs:   {len(pdbs)}")
    log.info(f"  Output: {batch_output}")

    if len(pdbs) < 2:
        log.error(f"Bio3D alignment requires ≥2 PDB files — found {len(pdbs)}. Skipping.")
        return False

    batch_output.mkdir(parents=True, exist_ok=True)
    work = batch_output / "work"

    anarci_dir       = work / "01_anarci"
    aligned_dir      = work / "02_aligned"
    surfmap_main_dir = work / "03_surfmap"
    sap_pdb_dir      = work / "04_sap_pdbs"
    surfmap_sap_dir  = work / "04_surfmap_sap"
    for d in [anarci_dir, aligned_dir, surfmap_main_dir, sap_pdb_dir, surfmap_sap_dir]:
        d.mkdir(parents=True, exist_ok=True)

    def stage(num, name, cmd):
        if num not in stages:
            return True
        log.info(f"  [Stage {num}] {name}...")
        rc, lines = log.run(cmd)
        if rc != 0:
            last = "\n".join(lines[-30:]) if lines else "(no output)"
            log.error(f"  [Stage {num}] FAILED (exit {rc})\n{last}")
            return False
        log.info(f"  [Stage {num}] OK")
        return True

    ok = True
    ok = ok and stage(1, "ANARCI IMGT numbering", [
        "Rscript", SCRIPTS / "01_anarci_numbering.R",
        "--input_dir",  str(batch_input),
        "--output_dir", str(anarci_dir),
    ])
    ok = ok and stage(2, "Bio3D structural alignment", [
        "Rscript", SCRIPTS / "02_bio3d_alignment.R",
        "--input_dir",  str(anarci_dir / "final_output"),
        "--output_dir", str(aligned_dir),
    ])
    ok = ok and stage(3, "SURFMAP — 6 channels", [
        "python", SCRIPTS / "03_run_surfmap.py",
        "--input_dir",  str(aligned_dir),
        "--output_dir", str(surfmap_main_dir),
        "--properties", "kyte_doolittle,wimley_white,stickiness,"
                        "circular_variance,electrostatics,bfactor",
    ])
    if 4 in stages and ok:
        log.info("  [Stage 4a] SAP computation...")
        rc, lines = log.run([
            "python", SCRIPTS / "04_compute_sap.py",
            "--input_dir",  str(aligned_dir),
            "--output_dir", str(sap_pdb_dir),
        ])
        if rc != 0:
            log.error(f"  [Stage 4a] FAILED (exit {rc})")
            ok = False
        else:
            log.info("  [Stage 4a] OK")

        if ok:
            log.info("  [Stage 4b] SURFMAP — SAP channel...")
            rc, lines = log.run([
                "python", SCRIPTS / "03_run_surfmap.py",
                "--input_dir",  str(sap_pdb_dir),
                "--output_dir", str(surfmap_sap_dir),
                "--properties", "bfactor",
            ])
            if rc != 0:
                log.error(f"  [Stage 4b] FAILED (exit {rc})")
                ok = False
            else:
                log.info("  [Stage 4b] OK")

    ok = ok and stage(5, "Assemble multichannel NPZ", [
        "python", SCRIPTS / "05_assemble_dataset.py",
        "--surfmap_main_dir", str(surfmap_main_dir),
        "--surfmap_sap_dir",  str(surfmap_sap_dir),
        "--output_path",      str(batch_output / "multichannel_dataset.npz"),
    ])
    ok = ok and stage(6, "Image manipulation → 32 channels", [
        "python", SCRIPTS / "06_manipulate_images.py",
        "--input_path",  str(batch_output / "multichannel_dataset.npz"),
        "--output_path", str(batch_output / "multichannel_dataset_manipulated.npz"),
    ])
    ok = ok and stage(7, "Feature extraction", [
        "python", SCRIPTS / "07_extract_features.py",
        "--input_path",  str(batch_output / "multichannel_dataset_manipulated.npz"),
        "--output_path", str(batch_output / "protein_features.npz"),
    ])

    if ok:
        log.info(f"  BATCH COMPLETE ✓")
    else:
        log.error(f"  BATCH FAILED")
    return ok


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Antibody feature generation pipeline")
    parser.add_argument("--input",      required=True,
                        help="Root input directory (scanned recursively for PDB batches)")
    parser.add_argument("--output",     required=True,
                        help="Root output directory (mirrors input structure)")
    parser.add_argument("--start_from", type=int, default=1,
                        help="Start from stage N (1-7), default 1")
    parser.add_argument("--only",       default=None,
                        help="Run only these stages, e.g. '3,4'")
    args = parser.parse_args()

    input_root  = Path(args.input).resolve()
    output_root = Path(args.output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = Logger(output_root / f"pipeline_run_{ts}.log")

    if args.only:
        stages = set(int(s) for s in args.only.split(","))
    else:
        stages = set(range(args.start_from, 8))

    log.info(f"Antibody Feature Generation Pipeline")
    log.info(f"  Input:   {input_root}")
    log.info(f"  Output:  {output_root}")
    log.info(f"  Stages:  {sorted(stages)}")
    log.info(f"  Log:     {log.path}")

    batches = find_pdb_batches(input_root)
    log.info(f"  Batches: {len(batches)}")
    for b in batches:
        n = len(list(b.glob("*.pdb")))
        log.info(f"    {b.relative_to(input_root)}  ({n} PDBs)")

    if not batches:
        log.error("No directories with .pdb files found. Exiting.")
        log.close()
        sys.exit(1)

    results = {}
    t_start = datetime.now()

    for batch_input in batches:
        batch_output = mirror(batch_input, input_root, output_root)
        ok = run_batch(batch_input, batch_output, stages, log)
        rel = str(batch_input.relative_to(input_root)) or "."
        results[rel] = ok

    elapsed = datetime.now() - t_start
    n_ok   = sum(v for v in results.values())
    n_fail = len(results) - n_ok

    log.info(f"")
    log.info(f"{'='*60}")
    log.info(f"PIPELINE SUMMARY")
    log.info(f"  Batches:  {len(results)}  |  OK: {n_ok}  |  Failed: {n_fail}")
    log.info(f"  Elapsed:  {elapsed}")
    for rel, ok in results.items():
        log.info(f"  [{'OK    ' if ok else 'FAILED'}] {rel}")
    log.info(f"  Log: {log.path}")
    log.close()

    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
