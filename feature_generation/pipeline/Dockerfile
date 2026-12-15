# ============================================================
# Antibody Feature Generation Pipeline
# Base: SURFMAP image (provides MSMS + APBS natively, no Docker-in-Docker)
# Adds: R + bio3d + msa (all via conda pre-compiled), ANARCI, Python deps
#
# R strategy: conda provides ALL R packages (pre-compiled, no source
# compilation) including the packages the SURFMAP base image had
# pre-installed (maps, mapproj, data.table, optparse, getopt) so
# that SURFMAP's own Rscript calls work with conda's R.
#
# REPRODUCIBILITY (2026-11-27)
# Every version below is pinned to the image that produced the results in
# the manuscript, read out of that image with `conda list --export` and
# `pip list --format=freeze`. The base image is pinned by digest, not by the
# mutable :2.2.0 tag. The single intended difference from that image is the
# SURFMAP particle-numbering patch applied below.
# ============================================================
FROM lopesi2bc/surfmap@sha256:352b0d358b3dcafd736f81d7990d04567fdcc266434f8bb2dd83af21878c3b19

SHELL ["/bin/bash", "-c"]

# SURFMAP base runs as non-root user 'surfmap'; switch to root for installs
USER root

# ── SURFMAP particle-numbering patch ─────────────────────────
# SURFMAP writes each particle's serial number in a seven-character field
# ('{0: >7}' in multival_csv_to_pdb.py), but parsePDBParticule in
# Structure.py reads only the last four characters of it (line[7:11]) and
# uses the result as a dict key. The key is the stripped string, so serials
# 10000-10999 become '0000'-'0999' and collide with nothing: the leading zero
# keeps them distinct from '0'-'999'. Collisions begin at serial 11000, which
# yields '1000' and overwrites particle 1000 with coordinates from elsewhere
# on the surface. A surface is therefore affected only if it has 11,000 or
# more particles. 67 of our 324 Fv surfaces do (overall median 10,715; range
# 10,095 to 12,058); the other 257 are untouched.
# Present in SURFMAP v2.0.0, v2.1.0 and v2.2.0. Found independently by
# another user, reported as i2bc/SURFMAP issue #32 (July 2026), and fixed by
# SURFMAP in v2.2.1 as line[4:11]. We pin and patch 2.2.0 instead so that the
# exact base image and the exact change are both on record; line[6:11] reads
# the whole seven-character field for any serial below 100,000, so it is
# identical in effect to SURFMAP's own fix on these data.
# The grep lines make the build fail if the target text is not exactly as
# expected, so a change in SURFMAP cannot slip through silently.
RUN test "$(grep -c 'numpart = line\[7:11\]' /surfmap/surfmap/tools/Structure.py)" = "1" \
    && sed -i 's/numpart = line\[7:11\]\.strip()/numpart = line[6:11].strip()/' \
        /surfmap/surfmap/tools/Structure.py \
    && grep -q 'numpart = line\[6:11\]\.strip()' /surfmap/surfmap/tools/Structure.py \
    && test "$(grep -c 'line\[7:11\]' /surfmap/surfmap/tools/Structure.py)" = "0"

# Minimal system deps: headless display + wget for Miniconda
RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb \
        wget \
    && rm -rf /var/lib/apt/lists/*

# ── Miniconda ────────────────────────────────────────────────
# Pinned installer, not "latest": the installer determines the base Python, so
# "latest" would silently change the interpreter on every rebuild. This one
# provides the Python 3.13 series used for the reported results.
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py313_26.9.4-1-Linux-x86_64.sh \
        -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh
ENV PATH=/opt/conda/bin:$PATH

# ── ANARCI + R + ALL R packages via conda (pinned) ───────────
# Includes SURFMAP's required R packages (maps, mapproj, data.table,
# optparse, getopt) so surfmap's internal Rscript calls work with
# conda's R. bioconductor-msa is what bio3d::pdbaln() requires.
# --override-channels avoids Anaconda ToS prompts.
RUN conda install -y --override-channels \
        -c conda-forge -c bioconda \
        anarci=2024.05.21=pyhdfd78af_0 \
        r-base=4.5.3=h502d0c9_2 \
        r-bio3d=2.4_5=r45h3697838_1 \
        r-dplyr=1.2.1=r45h3697838_0 \
        r-tidyr=1.3.2=r45h3697838_0 \
        r-stringr=1.6.0=r45h785f33e_0 \
        r-purrr=1.2.2=r45h54b55ab_0 \
        r-readr=2.2.0=r45h3697838_0 \
        bioconductor-msa=1.42.0=r45he8cd136_0 \
        r-maps=3.4.3=r45h54b55ab_1 \
        r-mapproj=1.2.12=r45h54b55ab_1 \
        r-data.table=1.17.8=r45h1c8cec4_1 \
        r-optparse=1.8.2=r45hc72bb7e_0 \
        r-getopt=1.21.1=r45ha770c72_0 \
    && conda clean -afy

# ── Python packages (pinned) ─────────────────────────────────
RUN pip install --no-cache-dir \
        numpy==2.4.6 \
        scipy==1.17.1 \
        pandas==3.0.3 \
        biopython==1.87 \
        scikit-image==0.26.0 \
        matplotlib==3.11.0 \
        pyyaml==6.0.3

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
