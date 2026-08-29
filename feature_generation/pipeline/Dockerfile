# ============================================================
# Antibody Feature Generation Pipeline
# Base: SURFMAP image (provides MSMS + APBS natively, no Docker-in-Docker)
# Adds: R + bio3d + msa (all via conda pre-compiled), ANARCI, Python deps
#
# R strategy: conda provides ALL R packages (pre-compiled, no source
# compilation) including the packages the SURFMAP base image had
# pre-installed (maps, mapproj, data.table, optparse, getopt) so
# that SURFMAP's own Rscript calls work with conda's R.
# ============================================================
FROM lopesi2bc/surfmap:2.2.0

SHELL ["/bin/bash", "-c"]

# SURFMAP base runs as non-root user 'surfmap'; switch to root for installs
USER root

# Minimal system deps: headless display + wget for Miniconda
RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb \
        wget \
    && rm -rf /var/lib/apt/lists/*

# ── Miniconda ────────────────────────────────────────────────
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
        -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh
ENV PATH=/opt/conda/bin:$PATH

# ── ANARCI + R + ALL R packages via conda ───────────────────
# Includes SURFMAP's required R packages (maps, mapproj, data.table,
# optparse, getopt) so surfmap's internal Rscript calls work with
# conda's R. bioconductor-msa is what bio3d::pdbaln() requires.
# --override-channels avoids Anaconda ToS prompts.
RUN conda install -y --override-channels \
        -c conda-forge -c bioconda \
        anarci=2024.05.21 \
        r-base \
        r-bio3d \
        r-dplyr \
        r-tidyr \
        r-stringr \
        r-purrr \
        r-readr \
        bioconductor-msa \
        r-maps \
        r-mapproj \
        r-data.table \
        r-optparse \
        r-getopt \
    && conda clean -afy

# ── Python packages ──────────────────────────────────────────
RUN pip install --no-cache-dir \
        numpy \
        scipy \
        pandas \
        biopython \
        scikit-image \
        matplotlib \
        pyyaml

# ── Pipeline scripts (build context = feature_generation/) ──
COPY pipeline/scripts/ /pipeline/scripts/
COPY pipeline/run_pipeline.py /pipeline/
COPY pipeline/config.yaml /pipeline/
# 3D method: raw-3D save + surface-graph feature extractor + orchestrator
COPY extract_features_3d.py save_raw_3d.py run_3d.py /pipeline/

WORKDIR /data

# Default = the reproducible 3D pipeline (raw PDBs -> surface_particles_3d.npz + features_3d.npz).
# The lower-level per-step entrypoint is available via: --entrypoint python ... /pipeline/run_pipeline.py
ENTRYPOINT ["python", "/pipeline/run_3d.py"]
CMD ["--help"]
