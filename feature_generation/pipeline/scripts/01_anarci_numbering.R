#!/usr/bin/env Rscript
# Stage 1: ANARCI IMGT numbering
# Converts raw Fv PDB files into IMGT-annotated PDBs with CDR B-factor mask.
# Adapted from anarci_imgt_numbering_fixed_v3.Rmd — Docker call replaced with native ANARCI CLI.
#
# Usage:
#   Rscript 01_anarci_numbering.R --input_dir /data/input_pdbs --output_dir /work/01_anarci

suppressPackageStartupMessages({
  library(bio3d)
  library(dplyr)
  library(stringr)
  library(readr)
  library(tidyr)
  library(purrr)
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

input_dir  <- get_arg("--input_dir")
output_dir <- get_arg("--output_dir", input_dir)

chains_to_process <- c("H", "L")
overwrite_outputs  <- TRUE

# ── Subfolders ─────────────────────────────────────────────────────────────────
dir_fasta  <- file.path(output_dir, "fasta_files")
dir_anarci <- file.path(output_dir, "anarci_csv")
dir_annot  <- file.path(output_dir, "annotation_csv")
dir_single <- file.path(output_dir, "annotated_single_chain_pdb")
dir_final  <- file.path(output_dir, "final_output")
dir_logs   <- file.path(output_dir, "logs")

for (d in c(dir_fasta, dir_anarci, dir_annot, dir_single, dir_final, dir_logs)) {
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
}

# ── Helpers ────────────────────────────────────────────────────────────────────
imgt_region <- function(numeric_pos) {
  dplyr::case_when(
    numeric_pos >= 1   & numeric_pos <= 26  ~ "FR1",
    numeric_pos >= 27  & numeric_pos <= 38  ~ "CDR1",
    numeric_pos >= 39  & numeric_pos <= 55  ~ "FR2",
    numeric_pos >= 56  & numeric_pos <= 65  ~ "CDR2",
    numeric_pos >= 66  & numeric_pos <= 104 ~ "FR3",
    numeric_pos >= 105 & numeric_pos <= 117 ~ "CDR3",
    numeric_pos >= 118 & numeric_pos <= 129 ~ "FR4",
    TRUE ~ NA_character_
  )
}

region_to_score <- function(region) {
  dplyr::case_when(
    region %in% c("FR1","FR2","FR3","FR4") ~ 0.0,
    region %in% c("CDR1","CDR2")           ~ 0.5,
    region %in% c("CDR3")                  ~ 1.0,
    TRUE                                   ~ NA_real_
  )
}

aa3to1 <- function(x) {
  map <- c(
    ALA="A",ARG="R",ASN="N",ASP="D",CYS="C",GLN="Q",GLU="E",GLY="G",HIS="H",ILE="I",
    LEU="L",LYS="K",MET="M",PHE="F",PRO="P",SER="S",THR="T",TRP="W",TYR="Y",VAL="V",
    SEC="U",PYL="O",ASX="B",GLX="Z",XLE="J",UNK="X",MSE="M"
  )
  out <- unname(map[toupper(x)])
  out[is.na(out)] <- "X"
  out
}

extract_chain_sequence <- function(pdb, chain_id) {
  inds <- atom.select(pdb, chain = chain_id, elety = "CA", protein = TRUE)
  if (length(inds$atom) == 0) return(NULL)
  a <- pdb$atom[inds$atom, ]
  tibble(
    chain    = a$chain,
    resno    = a$resno,
    insert   = ifelse(is.na(a$insert), "", a$insert),
    resid3   = a$resid,
    aa       = aa3to1(a$resid),
    seq_index = seq_len(nrow(a))
  )
}

parse_anarci_csv <- function(csv_path) {
  df <- readr::read_csv(csv_path, col_types = readr::cols(.default = readr::col_character()),
                        show_col_types = FALSE)
  pos_cols <- names(df)[stringr::str_detect(names(df), "^[0-9]+$")]
  if (length(pos_cols) == 0) stop("No numeric IMGT columns in ANARCI CSV: ", csv_path)

  if ("domain_no" %in% names(df)) {
    row_df <- dplyr::filter(df, .data$domain_no == "0")
    if (nrow(row_df) == 0) row_df <- df[1, , drop = FALSE]
  } else {
    row_df <- df[1, , drop = FALSE]
  }

  seqstart <- if ("seqstart_index" %in% names(row_df)) suppressWarnings(as.integer(row_df$seqstart_index[[1]])) else 0L
  if (is.na(seqstart)) seqstart <- 0L
  seqend   <- if ("seqend_index" %in% names(row_df)) suppressWarnings(as.integer(row_df$seqend_index[[1]])) else NA_integer_

  rows <- row_df %>%
    dplyr::select(dplyr::all_of(pos_cols)) %>%
    tidyr::pivot_longer(cols = dplyr::everything(), names_to = "pos_label", values_to = "aa") %>%
    dplyr::mutate(
      aa = stringr::str_trim(as.character(.data$aa)),
      aa = dplyr::case_when(
        aa %in% c("TRUE","T")  ~ "T",
        aa %in% c("FALSE","F") ~ "F",
        TRUE ~ aa
      )
    ) %>%
    dplyr::filter(!is.na(.data$aa), .data$aa != "", .data$aa != "-", .data$aa != "NA") %>%
    dplyr::filter(stringr::str_detect(.data$aa, "^[A-Z]$")) %>%
    dplyr::mutate(
      num_pos = as.integer(.data$pos_label),
      anarci_index = dplyr::row_number(),
      region = imgt_region(.data$num_pos),
      score  = region_to_score(.data$region)
    )

  if (nrow(rows) == 0) stop("ANARCI CSV parsed but no non-gap residues: ", csv_path)
  list(rows = rows, seqstart_index = seqstart, seqend_index = seqend)
}

best_offset_align <- function(chain_aa, anarci_aa) {
  max_off <- max(0, length(chain_aa) - length(anarci_aa))
  best_m <- Inf; best_o <- 0L
  for (off in 0:max_off) {
    k <- min(length(anarci_aa), length(chain_aa) - off)
    if (k <= 0) next
    mm <- sum(chain_aa[(1:k) + off] != anarci_aa[1:k], na.rm = TRUE)
    if (mm < best_m) { best_m <- mm; best_o <- off }
  }
  list(offset = best_o, mismatches = best_m)
}

build_mapping <- function(chain_tbl, parsed) {
  anarci_tbl <- parsed$rows
  start_row  <- parsed$seqstart_index + 1L
  if (is.na(start_row) || start_row < 1) start_row <- 1L
  nA     <- nrow(anarci_tbl)
  idx_end   <- min(nrow(chain_tbl), start_row + nA - 1L)
  idx_start <- max(1L, idx_end - nA + 1L)
  chain_seg1 <- chain_tbl %>% dplyr::slice(idx_start:idx_end)
  n1 <- min(nrow(chain_seg1), nA)
  mm1 <- if (n1 > 0) sum(chain_seg1$aa[1:n1] != anarci_tbl$aa[1:n1], na.rm = TRUE) else Inf
  bo  <- best_offset_align(chain_tbl$aa, anarci_tbl$aa)
  off <- bo$offset
  chain_seg2 <- chain_tbl %>% dplyr::slice((1:nA) + off)
  n2  <- min(nrow(chain_seg2), nA)
  mm2 <- if (n2 > 0) sum(chain_seg2$aa[1:n2] != anarci_tbl$aa[1:n2], na.rm = TRUE) else Inf

  if (is.finite(mm2) && mm2 < mm1) {
    chain_use <- chain_seg2 %>% dplyr::slice(1:n2); anarci_use <- anarci_tbl %>% dplyr::slice(1:n2)
    mode <- "best_offset"; mismatches <- mm2; used_offset <- off
  } else {
    chain_use <- chain_seg1 %>% dplyr::slice(1:n1); anarci_use <- anarci_tbl %>% dplyr::slice(1:n1)
    mode <- "seqstart"; mismatches <- mm1; used_offset <- idx_start - 1L
  }

  map_tbl <- chain_use %>%
    dplyr::bind_cols(anarci_use %>% dplyr::select(pos_label, num_pos, region, score, anarci_aa = aa))
  list(map_tbl = map_tbl, mismatches = mismatches, mapping_mode = mode,
       used_offset = used_offset, anarci_n = nA)
}

apply_scores_to_chain <- function(atom_df, map_tbl, chain_id) {
  changed <- 0L
  for (i in seq_len(nrow(map_tbl))) {
    rr <- map_tbl$resno[i]; ins <- map_tbl$insert[i]; sc <- map_tbl$score[i]
    if (is.na(sc)) next
    idx <- which(atom_df$chain == chain_id & atom_df$resno == rr &
                   ifelse(is.na(atom_df$insert), "", atom_df$insert) == ins)
    if (length(idx) > 0) { atom_df$b[idx] <- sc; changed <- changed + length(idx) }
  }
  list(atom_df = atom_df, changed_atoms = changed)
}

# ── Process one PDB ────────────────────────────────────────────────────────────
process_one_pdb <- function(pdb_path) {
  base <- tools::file_path_sans_ext(basename(pdb_path))
  message("Processing: ", base)

  pdb <- tryCatch(read.pdb(pdb_path), error = function(e) e)
  if (inherits(pdb, "error")) {
    warning("read.pdb failed for ", base, ": ", pdb$message)
    return(invisible(NULL))
  }

  orig_atom <- pdb$atom
  mod_pdb   <- pdb

  for (ch in chains_to_process) {
    chain_tbl <- extract_chain_sequence(pdb, ch)
    if (is.null(chain_tbl)) next

    seq_string <- paste(chain_tbl$aa, collapse = "")
    fasta_file <- file.path(dir_fasta, paste0(base, "_chain_", ch, ".fasta"))
    writeLines(c(paste0(">", base, "_chain_", ch), seq_string), fasta_file)

    stale <- list.files(dir_anarci, pattern = paste0("^", base, "_anarci_chain.*\\.csv$"), full.names = TRUE)
    if (length(stale) > 0) file.remove(stale)

    # ── Native ANARCI call (no Docker) ───────────────────────────────────────
    out_prefix <- file.path(dir_anarci, paste0(base, "_anarci_chain"))
    msg    <- system2("ANARCI",
                      c("-i", fasta_file, "--scheme", "imgt", "--csv",
                        "--outfile", out_prefix),
                      stdout = TRUE, stderr = TRUE)
    status <- attr(msg, "status"); if (is.null(status)) status <- 0L

    if (status != 0L) {
      warning("ANARCI failed for chain ", ch, " of ", base, ": ", paste(msg, collapse = " "))
      next
    }

    csv_candidates <- list.files(dir_anarci,
                                 pattern = paste0("^", base, "_anarci_chain.*\\.csv$"),
                                 full.names = TRUE)
    if (length(csv_candidates) == 0) {
      warning("No ANARCI CSV found for chain ", ch, " of ", base)
      next
    }
    info    <- file.info(csv_candidates)
    csv_out <- rownames(info)[which.max(info$mtime)]

    parsed <- tryCatch(parse_anarci_csv(csv_out), error = function(e) e)
    if (inherits(parsed, "error")) {
      warning("parse_anarci_csv failed chain ", ch, ": ", parsed$message)
      next
    }

    bm      <- build_mapping(chain_tbl, parsed)
    map_tbl <- bm$map_tbl

    annot_csv <- file.path(dir_annot, paste0(base, "_chain_", ch, "_imgt_annotation.csv"))
    readr::write_csv(map_tbl, annot_csv)

    ap <- apply_scores_to_chain(mod_pdb$atom, map_tbl, ch)
    mod_pdb$atom <- ap$atom_df
  }

  final_pdb <- file.path(dir_final, paste0(base, "_imgt_regions_combined.pdb"))
  write.pdb(mod_pdb, file = final_pdb)
  message("  -> ", final_pdb)
  invisible(final_pdb)
}

# ── Run all PDBs ───────────────────────────────────────────────────────────────
pdb_files <- list.files(input_dir, pattern = "\\.pdb$", full.names = TRUE, ignore.case = TRUE)
if (length(pdb_files) == 0) stop("No .pdb files found in input_dir: ", input_dir)

cat("Found", length(pdb_files), "PDB files in", input_dir, "\n")

results <- lapply(pdb_files, function(p) {
  tryCatch(process_one_pdb(p), error = function(e) {
    warning("Unhandled error for ", basename(p), ": ", e$message)
    invisible(NULL)
  })
})

n_success <- sum(!sapply(results, is.null))
cat("\nDone:", n_success, "/", length(pdb_files), "PDBs processed.\n")
cat("Output in:", dir_final, "\n")
