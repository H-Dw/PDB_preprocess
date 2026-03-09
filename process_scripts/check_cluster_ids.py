"""Check whether cluster_1_id and cluster_2_id in indices.csv are valid representative IDs.

A valid cluster ID must appear as a *representative* (first column) in the
prot_clsts_mono_mmseqs2.txt mapping file.  Any ID that is only a *member*
(non-representative) or is completely absent from the mapping file is flagged
as invalid.

Usage:
    python check_cluster_ids.py \
        --mapping_file  /path/to/prot_clsts_mono_mmseqs2.txt \
        --indices_csv   /path/to/indices.csv \
        [--log_level    DEBUG|INFO|WARNING|ERROR]
"""

import argparse
import logging
import os
import sys

import pandas as pd

from utils import tfold_init


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_representative_ids(mapping_fpath: str) -> set:
    """Parse the MMseqs2 cluster file and return the set of representative IDs.

    File format (space-separated):
        <rep_id>  <member_id_1>  <member_id_2>  ...

    The first token on each line is the cluster representative.

    Args:
        mapping_fpath: path to prot_clsts_mono_mmseqs2.txt

    Returns:
        rep_ids:    set of representative IDs (first column of every line)
        member_ids: set of ALL IDs that appear in the file (reps + members)
    """
    rep_ids: set = set()
    member_ids: set = set()

    if not os.path.exists(mapping_fpath):
        logging.error("Mapping file not found: %s", mapping_fpath)
        sys.exit(1)

    with open(mapping_fpath, "r", encoding="UTF-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 2:
                logging.warning(
                    "Line %d has only %d token(s), expected at least 2 — skipped: %s",
                    lineno, len(parts), line.rstrip(),
                )
                continue
            rep_ids.add(parts[0])
            member_ids.update(parts)

    logging.info(
        "Mapping file loaded: %d representative IDs, %d total member IDs",
        len(rep_ids), len(member_ids),
    )
    return rep_ids, member_ids


def check_cluster_column(
    df: pd.DataFrame,
    col: str,
    rep_ids: set,
    member_ids: set,
) -> dict:
    """Check one cluster-ID column and return a summary dict.

    Three categories of invalid IDs are distinguished:
      - 'member_only'  : ID exists in the mapping file but is NOT a representative
      - 'absent'       : ID does not appear in the mapping file at all (likely a
                         fallback value such as '<pdb_id>_<chain_id>')
      - 'empty'        : ID is NaN / empty string

    Args:
        df:         full indices DataFrame
        col:        column name to check ('cluster_1_id' or 'cluster_2_id')
        rep_ids:    set of valid representative IDs
        member_ids: set of all IDs present in the mapping file

    Returns:
        summary dict with counts and example bad rows
    """
    # Only rows where the column is non-empty are relevant
    non_empty_mask = df[col].notna() & (df[col].astype(str).str.strip() != "")
    non_empty_df = df[non_empty_mask].copy()
    empty_count = len(df) - len(non_empty_df)

    ids = non_empty_df[col].astype(str)

    valid_mask    = ids.isin(rep_ids)
    member_mask   = (~valid_mask) & ids.isin(member_ids)
    absent_mask   = (~valid_mask) & (~ids.isin(member_ids))

    valid_df      = non_empty_df[valid_mask]
    member_df     = non_empty_df[member_mask]
    absent_df     = non_empty_df[absent_mask]

    summary = {
        "column":           col,
        "total_rows":       len(df),
        "empty_count":      empty_count,
        "valid_count":      len(valid_df),
        "member_only_count": len(member_df),
        "absent_count":     len(absent_df),
        "member_only_df":   member_df,
        "absent_df":        absent_df,
    }
    return summary


def log_summary(summary: dict, n_examples: int = 10) -> None:
    """Log a human-readable summary for one column check."""
    col              = summary["column"]
    total            = summary["total_rows"]
    empty            = summary["empty_count"]
    valid            = summary["valid_count"]
    member_only      = summary["member_only_count"]
    absent           = summary["absent_count"]
    member_only_df   = summary["member_only_df"]
    absent_df        = summary["absent_df"]

    logging.info("=" * 60)
    logging.info("Column: %s", col)
    logging.info("  Total rows          : %d", total)
    logging.info("  Empty / NaN         : %d", empty)
    logging.info("  Valid (rep ID)      : %d", valid)
    logging.info("  Invalid — member only (not a rep) : %d", member_only)
    logging.info("  Invalid — absent from mapping     : %d", absent)

    # ---- member-only IDs ----
    if member_only > 0:
        logging.warning(
            "[%s] %d rows have a cluster ID that is a *member* but NOT a "
            "representative in the mapping file.",
            col, member_only,
        )
        unique_bad_ids = member_only_df[col].unique()
        logging.warning(
            "  Unique member-only IDs (%d total, showing up to %d): %s",
            len(unique_bad_ids),
            n_examples,
            list(unique_bad_ids[:n_examples]),
        )
        logging.warning(
            "  Example rows (up to %d):\n%s",
            n_examples,
            member_only_df.head(n_examples).to_string(index=False),
        )

    # ---- absent IDs ----
    if absent > 0:
        logging.warning(
            "[%s] %d rows have a cluster ID that is completely ABSENT from "
            "the mapping file (likely a fallback '<pdb_id>_<chain_id>' value).",
            col, absent,
        )
        unique_absent_ids = absent_df[col].unique()
        logging.warning(
            "  Unique absent IDs (%d total, showing up to %d): %s",
            len(unique_absent_ids),
            n_examples,
            list(unique_absent_ids[:n_examples]),
        )
        logging.warning(
            "  Example rows (up to %d):\n%s",
            n_examples,
            absent_df.head(n_examples).to_string(index=False),
        )

    if member_only == 0 and absent == 0:
        logging.info("  [OK] All non-empty %s values are valid representative IDs.", col)

    logging.info("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_check(mapping_fpath: str, indices_csv_path: str, n_examples: int = 10) -> None:
    """Run the full cluster-ID validity check.

    Args:
        mapping_fpath:    path to prot_clsts_mono_mmseqs2.txt
        indices_csv_path: path to indices.csv
        n_examples:       max number of example bad rows to print per category
    """
    # 1. Load representative IDs from mapping file
    rep_ids, member_ids = load_representative_ids(mapping_fpath)

    # 2. Load indices CSV
    if not os.path.exists(indices_csv_path):
        logging.error("Indices CSV not found: %s", indices_csv_path)
        sys.exit(1)

    logging.info("Loading indices CSV: %s", indices_csv_path)
    df = pd.read_csv(indices_csv_path, dtype=str, keep_default_na=False, na_values=[""])
    logging.info("Total rows in indices CSV: %d", len(df))

    # Log type breakdown
    if "type" in df.columns:
        type_counts = df["type"].value_counts().to_dict()
        logging.info("Row type breakdown: %s", type_counts)

    # 3. Check cluster_1_id (present in both 'chain' and 'interface' rows)
    if "cluster_1_id" not in df.columns:
        logging.error("Column 'cluster_1_id' not found in indices CSV.")
        sys.exit(1)

    summary_1 = check_cluster_column(df, "cluster_1_id", rep_ids, member_ids)
    log_summary(summary_1, n_examples=n_examples)

    # 4. Check cluster_2_id (only meaningful for 'interface' rows)
    if "cluster_2_id" not in df.columns:
        logging.error("Column 'cluster_2_id' not found in indices CSV.")
        sys.exit(1)

    # For cluster_2_id, restrict to interface rows only (chain rows have empty cluster_2_id)
    intf_df = df[df["type"] == "interface"].copy() if "type" in df.columns else df.copy()
    logging.info("Checking cluster_2_id on %d interface rows only.", len(intf_df))
    summary_2 = check_cluster_column(intf_df, "cluster_2_id", rep_ids, member_ids)
    log_summary(summary_2, n_examples=n_examples)

    # 5. Overall summary
    total_invalid = (
        summary_1["member_only_count"] + summary_1["absent_count"]
        + summary_2["member_only_count"] + summary_2["absent_count"]
    )

    logging.info("=" * 60)
    logging.info("OVERALL RESULT")
    logging.info(
        "  cluster_1_id — invalid (member-only): %d, invalid (absent): %d",
        summary_1["member_only_count"], summary_1["absent_count"],
    )
    logging.info(
        "  cluster_2_id — invalid (member-only): %d, invalid (absent): %d",
        summary_2["member_only_count"], summary_2["absent_count"],
    )
    if total_invalid == 0:
        logging.info("  [PASS] All cluster IDs are valid representative IDs.")
    else:
        logging.warning(
            "  [FAIL] %d invalid cluster ID(s) detected across both columns.",
            total_invalid,
        )
    logging.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Check whether cluster_1_id / cluster_2_id in indices.csv "
            "are valid representative IDs from the MMseqs2 mapping file."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mapping_file",
        type=str,
        default="/aceph/dataset/PDB_database/processed_pdb_5A/prot_clsts_mono_mmseqs2.txt",
        help="Path to prot_clsts_mono_mmseqs2.txt (MMseqs2 cluster output).",
    )
    parser.add_argument(
        "--indices_csv",
        type=str,
        default="/aceph/dataset/PDB_database/processed_pdb_5A/indices.csv",
        help="Path to indices.csv generated by build_hdf5_files_ic.py.",
    )
    parser.add_argument(
        "--n_examples",
        type=int,
        default=10,
        help="Number of example bad rows to print per invalid category.",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )
    args = parser.parse_args()

    tfold_init(verb_levl=args.log_level)

    run_check(
        mapping_fpath=args.mapping_file,
        indices_csv_path=args.indices_csv,
        n_examples=args.n_examples,
    )


if __name__ == "__main__":
    main()
