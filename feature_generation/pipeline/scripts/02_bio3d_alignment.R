#!/usr/bin/env Rscript
# Stage 2: Bio3D structural alignment (Method D)
# Superimposes antibody Fv structures using consensus framework Cα anchors.
# Adapted from Bio3D20v14_bmask_consensusFR_align_colors_v5.Rmd — headless, no rgl plots.
#
# Usage:
#   Rscript 02_bio3d_alignment.R --input_dir /work/01_anarci/final_output --output_dir /work/02_aligned

# ── Headless rgl (must be set BEFORE library(rgl)) ────────────────────────────
options(rgl.useNULL = TRUE)

suppressPackageStartupMessages({
  library(bio3d)
  library(tools)
})

# ── Parse args ────────────────────────────────────────────────────────────────
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  i <- which(args == flag)
  if (length(i) == 0 || i == length(args)) {
    if (is.null(default)) stop("Required argument missing: ", flag)
    return(default)
  }
  args[i + 1]
}

pdb_dir    <- get_arg("--input_dir")
output_dir <- get_arg("--output_dir")

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# ── Alignment settings (match original notebook exactly) ─────────────────────
OUTWARD_AXIS          <- c(-1, 0, 0)
LOCK_ROLL             <- TRUE
# Rotation (deg) about the outward (Fab) axis. The CDR sits on this axis so it stays
# centered in the projection; the twist rotates the surrounding surface around it.
# Parameterized via TWIST_DEG env var so the pipeline can emit both the canonical
# orientation and a rotated one for the rotation-invariance analysis. Default 90
# preserves prior behavior; the analysis runs it at two values 90 deg apart.
OUTWARD_AXIS_TWIST_DEG <- suppressWarnings(as.numeric(Sys.getenv("TWIST_DEG", "90")))
if (is.na(OUTWARD_AXIS_TWIST_DEG)) OUTWARD_AXIS_TWIST_DEG <- 90
cat("Orientation twist about Fab axis (deg):", OUTWARD_AXIS_TWIST_DEG, "\n")
ORIGIN_MODE           <- "structure"

CONSENSUS_FR_MIN_FRACTION      <- 0.90
CONSENSUS_PRESENT_MIN_FRACTION <- 1.00
CONSENSUS_CDR_MIN_FRACTION     <- 0.50
B_SNAP_TOL                     <- 0.05
COORD_KEY_DIGITS               <- 3

D_STABILITY_KEEP_FRACTION <- 0.90
D_STABILITY_MIN_KEEP      <- 24
D_STABILITY_SCORE         <- "mean"

# ── Helpers ────────────────────────────────────────────────────────────────────
xyzrow_to_ca <- function(x) matrix(x, ncol = 3, byrow = TRUE)

ca_to_xyz_inds <- function(ca_idx) {
  ca_idx <- sort(unique(ca_idx))
  as.vector(rbind(3*ca_idx - 2, 3*ca_idx - 1, 3*ca_idx))
}

coord_key <- function(xyz, d = 3) {
  paste(round(xyz[,1],d), round(xyz[,2],d), round(xyz[,3],d), sep="|")
}

classify_b_levels <- function(bvals, b_non=0.0, b_cdr=0.5, b_cdr3=1.0, tol=0.05) {
  targets <- c(b_non, b_cdr, b_cdr3)
  cls     <- rep(NA_character_, length(bvals))
  fin     <- which(is.finite(bvals))
  if (length(fin) == 0) return(cls)
  dif    <- abs(outer(bvals[fin], targets, "-"))
  nearest <- max.col(-dif, ties.method = "first")
  mind    <- dif[cbind(seq_along(nearest), nearest)]
  ok      <- (mind <= tol)
  cls_fin <- rep(NA_character_, length(fin))
  cls_fin[ok & nearest == 1] <- "noncdr"
  cls_fin[ok & nearest == 2] <- "cdr"
  cls_fin[ok & nearest == 3] <- "cdr3"
  cls[fin] <- cls_fin
  cls
}

map_gap_ca_to_pdb_ca <- function(pdb_file, ca_gap, coord_digits=3, map_dist_tol=0.20) {
  p        <- read.pdb(pdb_file, ATOM.only=TRUE, verbose=FALSE)
  ca_sel   <- atom.select(p, elety="CA")
  ca_atoms <- p$atom[ca_sel$atom, , drop=FALSE]
  ca_xyz   <- matrix(p$xyz[ca_sel$xyz], ncol=3, byrow=TRUE)
  b_raw_all <- as.numeric(ca_atoms$b)

  key_all <- coord_key(ca_xyz, coord_digits)
  key_gap <- coord_key(ca_gap, coord_digits)
  map_idx <- match(key_gap, key_all)

  missing <- which(is.na(map_idx))
  for (ii in missing) {
    d2 <- rowSums((ca_xyz - matrix(ca_gap[ii,], nrow(ca_xyz), 3, byrow=TRUE))^2)
    jj <- which.min(d2)
    if (!is.finite(d2[jj]) || sqrt(d2[jj]) > map_dist_tol)
      stop("Cannot map gap-free CA ", ii, " in ", basename(pdb_file))
    map_idx[ii] <- jj
  }

  b_raw_gap <- rep(NA_real_, nrow(ca_gap))
  b_raw_gap[!is.na(map_idx)] <- b_raw_all[map_idx[!is.na(map_idx)]]

  cls_gap <- rep(NA_character_, nrow(ca_gap))
  ok_gap  <- which(!is.na(b_raw_gap))
  if (length(ok_gap) > 0)
    cls_gap[ok_gap] <- classify_b_levels(b_raw_gap[ok_gap], tol=B_SNAP_TOL)

  list(ca_atoms=ca_atoms, ca_xyz=ca_xyz, map_idx=map_idx,
       b_raw_all=b_raw_all, b_raw_gap=b_raw_gap, cls_gap=cls_gap)
}

select_stable_anchor_ca <- function(xyz_fit, ref_id, anchor_ca,
                                    keep_fraction=0.90, min_keep=24, score="mean") {
  anchor_ca <- sort(unique(anchor_ca))
  ca_ref    <- xyzrow_to_ca(xyz_fit[ref_id,])
  D <- matrix(NA_real_, nrow(xyz_fit), length(anchor_ca))
  for (i in seq_len(nrow(xyz_fit))) {
    ca_i <- xyzrow_to_ca(xyz_fit[i,])
    dif  <- ca_i[anchor_ca,,drop=FALSE] - ca_ref[anchor_ca,,drop=FALSE]
    D[i,] <- sqrt(rowSums(dif^2))
  }
  score_vec <- if (score == "mean") colMeans(D, na.rm=TRUE) else apply(D, 2, sd, na.rm=TRUE)
  ord   <- order(score_vec)
  nkeep <- max(min_keep, ceiling(length(anchor_ca) * keep_fraction))
  nkeep <- min(nkeep, length(anchor_ca))
  sort(anchor_ca[ord[seq_len(nkeep)]])
}

rot_to_align <- function(a, b) {
  a <- a/sqrt(sum(a^2)); b <- b/sqrt(sum(b^2))
  v <- c(a[2]*b[3]-a[3]*b[2], a[3]*b[1]-a[1]*b[3], a[1]*b[2]-a[2]*b[1])
  s <- sqrt(sum(v^2)); c0 <- sum(a*b)
  if (s < 1e-10) {
    if (c0 > 0) return(diag(3))
    ax <- if (abs(a[1]) > 0.9) c(0,1,0) else c(1,0,0)
    v  <- c(a[2]*ax[3]-a[3]*ax[2], a[3]*ax[1]-a[1]*ax[3], a[1]*ax[2]-a[2]*ax[1])
    v  <- v/sqrt(sum(v^2))
    return(-diag(3) + 2*tcrossprod(v))
  }
  vx <- matrix(c(0,-v[3],v[2], v[3],0,-v[1], -v[2],v[1],0), 3,3, byrow=TRUE)
  diag(3) + vx + vx %*% vx * ((1-c0)/(s^2))
}

rot_about_axis <- function(axis, theta) {
  axis <- axis/sqrt(sum(axis^2)); ct <- cos(theta); st <- sin(theta)
  x <- axis[1]; y <- axis[2]; z <- axis[3]
  matrix(c(ct+x*x*(1-ct),   x*y*(1-ct)-z*st, x*z*(1-ct)+y*st,
           y*x*(1-ct)+z*st, ct+y*y*(1-ct),   y*z*(1-ct)-x*st,
           z*x*(1-ct)-y*st, z*y*(1-ct)+x*st, ct+z*z*(1-ct)), 3,3, byrow=TRUE)
}

compute_reorient_transform <- function(xyz_fit, ref_id, split_k,
                                       base_anchor_ca, cdr_ca,
                                       lock_roll=TRUE, outward_axis=c(-1,0,0),
                                       origin_mode="structure", twist_deg=90) {
  ca0      <- xyzrow_to_ca(xyz_fit[ref_id,])
  base_ctr <- colMeans(ca0[base_anchor_ca,,drop=FALSE])
  cdr_ctr  <- colMeans(ca0[cdr_ca,,drop=FALSE])
  origin_ctr <- if (origin_mode == "structure") colMeans(ca0) else cdr_ctr
  tvec <- -origin_ctr
  caT  <- (ca0 + matrix(tvec, nrow(ca0), 3, byrow=TRUE))
  axis_vec <- cdr_ctr - base_ctr
  R1 <- rot_to_align(axis_vec, outward_axis)
  if (!lock_roll) {
    u <- outward_axis/sqrt(sum(outward_axis^2))
    R <- if (twist_deg != 0) rot_about_axis(u, twist_deg*pi/180) %*% R1 else R1
    return(list(R=R, tvec=tvec))
  }
  ca1  <- caT %*% t(R1)
  Hctr <- colMeans(ca1[1:split_k,,drop=FALSE])
  Lctr <- colMeans(ca1[(split_k+1):nrow(ca1),,drop=FALSE])
  side <- Lctr - Hctr
  u    <- outward_axis/sqrt(sum(outward_axis^2))
  side <- side - sum(side*u)*u
  if (sqrt(sum(side^2)) < 1e-6) {
    R <- if (twist_deg != 0) rot_about_axis(u, twist_deg*pi/180) %*% R1 else R1
    return(list(R=R, tvec=tvec))
  }
  side <- side/sqrt(sum(side^2))
  ref  <- if (abs(sum(c(1,0,0)*u)) > 0.95) c(0,0,1) else c(1,0,0)
  xdir <- ref - sum(ref*u)*u; xdir <- xdir/sqrt(sum(xdir^2))
  crossp <- c(side[2]*xdir[3]-side[3]*xdir[2],
              side[3]*xdir[1]-side[1]*xdir[3],
              side[1]*xdir[2]-side[2]*xdir[1])
  ang   <- atan2(sum(u*crossp), sum(side*xdir))
  Rroll <- rot_about_axis(u, ang)
  R     <- Rroll %*% R1
  if (twist_deg != 0) R <- rot_about_axis(u, twist_deg*pi/180) %*% R
  list(R=R, tvec=tvec)
}

find_medoid_id <- function(xyz_mat, anchor_xyz_inds=NULL, do_fit=TRUE) {
  x  <- if (!is.null(anchor_xyz_inds)) xyz_mat[,anchor_xyz_inds,drop=FALSE] else xyz_mat
  n  <- nrow(x)
  ds <- rep(0, n)
  for (i in 1:n) for (j in 1:n) {
    if (i != j) ds[i] <- ds[i] + rmsd(x[i,], x[j,], fit=do_fit)
  }
  which.min(ds)
}

# ── Load and align PDBs ────────────────────────────────────────────────────────
pdb_files   <- list.files(pdb_dir, pattern="\\.pdb$", full.names=TRUE, ignore.case=TRUE)
if (length(pdb_files) == 0) stop("No .pdb files found in: ", pdb_dir)
struct_names <- tools::file_path_sans_ext(basename(pdb_files))

cat("Found", length(pdb_files), "PDB files.\n")
cat("Running pdbaln()...\n")
pdbs <- pdbaln(pdb_files, fit=FALSE, exefile="msa")

gaps_xyz    <- gap.inspect(pdbs$xyz)
xyz_nogap   <- pdbs$xyz[, gaps_xyz$f.inds, drop=FALSE]
rownames(xyz_nogap) <- struct_names

ca_ref <- xyzrow_to_ca(xyz_nogap[1,])
Npos   <- nrow(ca_ref)
cat("Gap-free aligned CA positions:", Npos, "\n")

d_jump  <- sqrt(rowSums((ca_ref[-1,] - ca_ref[-Npos,])^2))
split_k <- which.max(d_jump)
cat("H/L split at CA index:", split_k, "\n")

# ── Build consensus B-mask ─────────────────────────────────────────────────────
cat("Building per-structure B-mask mappings...\n")
mask_by_struct <- vector("list", length(pdb_files))
names(mask_by_struct) <- struct_names

for (i in seq_along(pdb_files)) {
  ca_i <- xyzrow_to_ca(xyz_nogap[i,])
  mask_by_struct[[i]] <- map_gap_ca_to_pdb_ca(pdb_files[i], ca_i,
                                               coord_digits=COORD_KEY_DIGITS)
}

class_mat <- matrix(NA_character_, nrow=length(pdb_files), ncol=Npos)
for (i in seq_along(mask_by_struct)) class_mat[i,] <- mask_by_struct[[i]]$cls_gap

present_frac <- colMeans(!is.na(class_mat))
fr_frac      <- colMeans(class_mat == "noncdr", na.rm=TRUE)
cdr_frac     <- colMeans((class_mat == "cdr") | (class_mat == "cdr3"), na.rm=TRUE)
cdr3_frac    <- colMeans(class_mat == "cdr3", na.rm=TRUE)

noncdr_ca <- which(present_frac >= CONSENSUS_PRESENT_MIN_FRACTION &
                   fr_frac      >= CONSENSUS_FR_MIN_FRACTION)
cdr_ca    <- which(present_frac >= CONSENSUS_PRESENT_MIN_FRACTION &
                   cdr_frac     >= CONSENSUS_CDR_MIN_FRACTION)
cdr_H3_ca <- which(present_frac >= CONSENSUS_PRESENT_MIN_FRACTION &
                   cdr3_frac    >= CONSENSUS_CDR_MIN_FRACTION)

if (length(cdr_ca) == 0) {
  ref_cls <- class_mat[1,]
  cdr_ca  <- which(ref_cls %in% c("cdr","cdr3"))
}
if (length(noncdr_ca) < 12) stop("Consensus non-CDR anchor too small: ", length(noncdr_ca))

cat("Consensus NON-CDR count:", length(noncdr_ca), "\n")
cat("Consensus CDR count:", length(cdr_ca), "\n")

# ── Method D: medoid + stability-pruned fit ────────────────────────────────────
cat("Finding medoid...\n")
anchorD_ca_all <- sort(unique(noncdr_ca))
ref_id_D       <- find_medoid_id(xyz_nogap, anchor_xyz_inds=ca_to_xyz_inds(anchorD_ca_all))
cat("Medoid:", struct_names[ref_id_D], "\n")

xyz_fit_D <- fit.xyz(
  fixed       = xyz_nogap[ref_id_D,],
  mobile      = xyz_nogap,
  fixed.inds  = ca_to_xyz_inds(anchorD_ca_all),
  mobile.inds = ca_to_xyz_inds(anchorD_ca_all)
)
rownames(xyz_fit_D) <- struct_names

anchorD_ca <- select_stable_anchor_ca(xyz_fit_D, ref_id_D, anchorD_ca_all,
                                      keep_fraction=D_STABILITY_KEEP_FRACTION,
                                      min_keep=D_STABILITY_MIN_KEEP,
                                      score=D_STABILITY_SCORE)
cat("Stability-pruned anchor size:", length(anchorD_ca), "(from", length(anchorD_ca_all), ")\n")

xyz_fit_D <- fit.xyz(
  fixed       = xyz_nogap[ref_id_D,],
  mobile      = xyz_nogap,
  fixed.inds  = ca_to_xyz_inds(anchorD_ca),
  mobile.inds = ca_to_xyz_inds(anchorD_ca)
)
rownames(xyz_fit_D) <- struct_names

# ── Orientation transform ──────────────────────────────────────────────────────
anchorA_ca <- sort(unique(noncdr_ca))  # use full FR pool for orientation axis estimate
xfm <- compute_reorient_transform(
  xyz_fit     = xyz_fit_D,
  ref_id      = ref_id_D,
  split_k     = split_k,
  base_anchor_ca = anchorA_ca,
  cdr_ca      = cdr_ca,
  lock_roll   = LOCK_ROLL,
  outward_axis = OUTWARD_AXIS,
  origin_mode = ORIGIN_MODE,
  twist_deg   = OUTWARD_AXIS_TWIST_DEG
)
cat("Orientation transform computed.\n")

# ── Export all-atom aligned + oriented PDBs ────────────────────────────────────
nogap_ca_to_full_xyz_inds <- function(anchor_ca, f_inds) {
  out <- integer(0)
  for (j in sort(unique(anchor_ca)))
    out <- c(out, f_inds[(3*j-2):(3*j)])
  out
}

anchorD_full_xyz_inds <- nogap_ca_to_full_xyz_inds(anchorD_ca, gaps_xyz$f.inds)

reorder_pdbs_for_ref <- function(pdbs, ref_row) {
  n   <- nrow(pdbs$xyz)
  ord <- c(ref_row, setdiff(seq_len(n), ref_row))
  out <- pdbs
  for (nm in names(out)) {
    x <- out[[nm]]
    if (is.matrix(x) && nrow(x) == n)      out[[nm]] <- x[ord,,drop=FALSE]
    else if (is.vector(x) && length(x)==n)  out[[nm]] <- x[ord]
    else if (is.list(x)  && length(x)==n)   out[[nm]] <- x[ord]
  }
  out
}

tmp_aligned <- tempfile()
dir.create(tmp_aligned)
pdb_prefix <- paste0(normalizePath(pdb_dir, winslash="/", mustWork=TRUE), "/")
pdb_ext    <- ".pdb"
pdbs$id    <- tools::file_path_sans_ext(basename(pdb_files))

pdbs_m <- if (ref_id_D != 1) reorder_pdbs_for_ref(pdbs, ref_id_D) else pdbs
cat("Running pdbfit()...\n")
pdbfit(pdbs_m,
       inds    = list(xyz = anchorD_full_xyz_inds),
       outpath = tmp_aligned,
       prefix  = pdb_prefix,
       pdbext  = pdb_ext)

cat("Applying orientation and writing final PDBs to", output_dir, "...\n")
aligned_files <- list.files(tmp_aligned, pattern="\\.pdb$", full.names=TRUE)

for (f in aligned_files) {
  pdb_a <- tryCatch(read.pdb(f, ATOM.only=TRUE, verbose=FALSE), error = function(e) {
    raw  <- readLines(f, warn=FALSE)
    keep <- grepl("^(ATOM  |HETATM)", raw)
    raw2 <- raw[keep]; raw2 <- substr(sprintf("%-80s", raw2), 1, 80)
    x <- suppressWarnings(as.numeric(substr(raw2, 31, 38)))
    y <- suppressWarnings(as.numeric(substr(raw2, 39, 46)))
    z <- suppressWarnings(as.numeric(substr(raw2, 47, 54)))
    good <- is.finite(x) & is.finite(y) & is.finite(z)
    tmp <- tempfile(fileext=".pdb"); writeLines(c(raw2[good],"END"), tmp)
    read.pdb(tmp, ATOM.only=TRUE, verbose=FALSE)
  })
  if (is.matrix(pdb_a$xyz)) pdb_a$xyz <- pdb_a$xyz[1,]
  xyz   <- matrix(pdb_a$xyz, ncol=3, byrow=TRUE)
  xyz2  <- (xyz + matrix(xfm$tvec, nrow(xyz), 3, byrow=TRUE)) %*% t(xfm$R)
  pdb_a$xyz <- as.xyz(as.vector(t(xyz2)))
  out_f <- file.path(output_dir, basename(f))
  write.pdb(pdb_a, file=out_f)
}

cat("Wrote", length(aligned_files), "PDBs to", output_dir, "\n")
unlink(tmp_aligned, recursive=TRUE)
