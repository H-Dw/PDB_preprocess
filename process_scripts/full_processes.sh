#!/usr/bin/env bash
# =============================================================================
# full_processes.sh — End-to-end PDB processing pipeline
#
# Usage:
#   bash full_processes.sh [OPTIONS]
#
# Options:
#   -r, --root_dir      Root directory of raw PDB data
#                       (default: /aceph/dataset/PDB_database)
#   -o, --out_dir       Output directory for all processed results
#                       (default: <root_dir>/processed_pdb_5A)
#   -i, --input_path    Path to the input FASTA file (pdb_seqres)
#                       (default: <root_dir>/pdb_seqres_2024_12_26.fasta)
#   -t, --threads       Number of parallel worker threads/processes
#                       (default: 64)
#   -h, --help          Show this help message and exit
# =============================================================================

set -euo pipefail

# -----------------------------------------------------------------------------
# Logger
# -----------------------------------------------------------------------------
LOG_DIR="$(cd "$(dirname "$0")" && pwd)/logs_$(date '+%Y%m%d_%H%M%S')"
mkdir -p "${LOG_DIR}"
PIPELINE_LOG="${LOG_DIR}/pipeline_$(date '+%Y%m%d_%H%M%S').log"

log() {
    local level="$1"; shift
    local msg="$*"
    local ts
    ts="$(date '+%Y-%m-%d %H:%M:%S')"
    local line="[${ts}] [${level}] ${msg}"
    echo "${line}"
    echo "${line}" >> "${PIPELINE_LOG}"
}

log_info()  { log "INFO " "$@"; }
log_warn()  { log "WARN " "$@"; }
log_error() { log "ERROR" "$@"; }

# Redirect all stdout/stderr to both terminal and log file
exec > >(tee -a "${PIPELINE_LOG}") 2>&1

# -----------------------------------------------------------------------------
# Default values
# -----------------------------------------------------------------------------
ROOT_DIR="/pdb_data"
OUT_DIR=""          # derived from ROOT_DIR if not set
INPUT_PATH=""       # derived from ROOT_DIR if not set
THREADS=300

# -----------------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------------
usage() {
    sed -n '/^# Usage:/,/^# =====/p' "$0" | grep -v "^# ====="
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -r|--root_dir)    ROOT_DIR="$2";    shift 2 ;;
        -o|--out_dir)     OUT_DIR="$2";     shift 2 ;;
        -i|--input_path)  INPUT_PATH="$2";  shift 2 ;;
        -t|--threads)     THREADS="$2";     shift 2 ;;
        -h|--help)        usage ;;
        *) log_error "Unknown option: $1"; usage ;;
    esac
done

# Derive paths if not explicitly provided
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/processed_pdb_5A}"
INPUT_PATH="${INPUT_PATH:-${ROOT_DIR}/pdb_seqres_2024_12_26.fasta}"

# Script directory (all Python scripts are co-located)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# -----------------------------------------------------------------------------
# Print configuration
# -----------------------------------------------------------------------------
log_info "============================================================"
log_info "PDB Processing Pipeline — Configuration"
log_info "  root_dir    : ${ROOT_DIR}"
log_info "  out_dir     : ${OUT_DIR}"
log_info "  input_path  : ${INPUT_PATH}"
log_info "  threads     : ${THREADS}"
log_info "  script_dir  : ${SCRIPT_DIR}"
log_info "  pipeline_log: ${PIPELINE_LOG}"
log_info "============================================================"

# -----------------------------------------------------------------------------
# Helper: run a step and check exit code
# -----------------------------------------------------------------------------
run_step() {
    local step_name="$1"; shift
    local step_log="${LOG_DIR}/${step_name}.log"
    log_info ">>> Starting step: ${step_name}"
    log_info "    Log: ${step_log}"

    if "$@" > >(tee -a "${step_log}") 2>&1; then
        log_info "<<< Step finished: ${step_name} [OK]"
    else
        log_error "<<< Step FAILED: ${step_name} (exit code $?)"
        exit 1
    fi
}

# # -----------------------------------------------------------------------------
# # Step 1: Build FASTA files
# # -----------------------------------------------------------------------------
# run_step "build_fas_files" \
#     python "${SCRIPT_DIR}/build_fas_files.py" \
#         --root_dir    "${ROOT_DIR}" \
#         --input_path  "${INPUT_PATH}" \
#         --out_dir     "${OUT_DIR}"

# # -----------------------------------------------------------------------------
# # Step 2: Build sequence clusters (MMSeqs2)
# # -----------------------------------------------------------------------------
# run_step "build_seq_clsts" \
#     python "${SCRIPT_DIR}/build_seq_clsts.py" \
#         --input_dir   "${OUT_DIR}" \
#         --method     mmseqs2

# # -----------------------------------------------------------------------------
# # Step 3: Build HDF5 files
# # -----------------------------------------------------------------------------
# run_step "build_hdf5_files" \
#     python "${SCRIPT_DIR}/build_hdf5_files_ic.py" \
#         --root_dir  "${ROOT_DIR}" \
#         --out_dir   "${OUT_DIR}" \
#         --id_mapping_file "${OUT_DIR}/id_mapping.txt" \
#         --n_threads "${THREADS}"

# -----------------------------------------------------------------------------
# Step 4: Cluster
# -----------------------------------------------------------------------------
run_step "clustering" \
    python "${SCRIPT_DIR}/fix_tsv_cluster_ids.py" \
    --mapping_file "${OUT_DIR}/prot_clsts_mono_mmseqs2.txt" \
    --interface_tsv "${OUT_DIR}/interface_residues.tsv" \
    --monomer_tsv "${OUT_DIR}/monomer_chains.tsv" \
    --all_monomer_tsv "${OUT_DIR}/monomer_chains_all.tsv" \
    --csv_file "${OUT_DIR}/indices.csv" 

# -----------------------------------------------------------------------------
# Step 5: Build subsets
# -----------------------------------------------------------------------------
run_step "build_subsets" \
    python "${SCRIPT_DIR}/build_subsets_tsv.py" \
        --monomer_tsv "${OUT_DIR}/monomer_chains_fixed.tsv" \
        --interface_tsv "${OUT_DIR}/interface_residues_fixed.tsv" \
        --output "${OUT_DIR}" \
        --val_split_ratio 0.01

# -----------------------------------------------------------------------------
# Step 6: Merge subsets for preprocessing
# -----------------------------------------------------------------------------
run_step "merge_subsets" \
    python "${SCRIPT_DIR}/merge_splits.py" --data_dir "${OUT_DIR}"

# -----------------------------------------------------------------------------
log_info "============================================================"
log_info "All steps completed successfully."
log_info "Full pipeline log: ${PIPELINE_LOG}"
log_info "============================================================"