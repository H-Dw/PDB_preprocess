#!/usr/bin/env python
"""
Check whether all expected .pt files are present in a preprocessed directory.

Usage:
    python check_pt_completeness.py \
        --pt_dir /path/to/pt_files \
        --tsv_file /path/to/all_interface_residues.tsv \
        [--missing_out /path/to/missing_list.tsv]
"""

import argparse
import logging
import os
import sys
import csv
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def scan_pt_files(pt_dir: str) -> set:
    """
    Scan the directory for all .pt files and return a set of filenames (without path).
    Uses os.scandir for efficiency over os.listdir / glob.
    """
    logger.info(f"Scanning .pt files in: {pt_dir}")
    pt_set = set()
    count = 0
    for entry in os.scandir(pt_dir):
        if entry.is_file() and entry.name.endswith(".pt"):
            pt_set.add(entry.name)
            count += 1
    logger.info(f"Found {count:,} .pt files in directory.")
    return pt_set


def check_completeness(pt_dir: str, tsv_file: str, missing_out: str = None):
    """
    Read TSV, build expected filenames, and check against existing .pt files.
    """
    # Step 1: Scan existing .pt files
    existing_files = scan_pt_files(pt_dir)

    # Step 2: Read TSV and check each expected file
    logger.info(f"Reading TSV file: {tsv_file}")

    n_total = 0
    n_found = 0
    n_missing = 0
    missing_records = []

    with open(tsv_file, "r") as f:
        reader = csv.DictReader(f, delimiter="\t")

        # Validate required columns exist
        required_cols = {"pdb_id", "chain_1_id"}
        if not required_cols.issubset(set(reader.fieldnames)):
            logger.error(
                f"TSV file missing required columns. "
                f"Expected: {required_cols}, Found: {reader.fieldnames}"
            )
            sys.exit(1)

        fieldnames = reader.fieldnames

        for row in reader:
            n_total += 1
            pdb_id = row["pdb_id"]
            chain_1_id = row["chain_1_id"]
            chain_2_id = row.get("chain_2_id", "").strip()

            if chain_2_id:
                expected_name = f"{pdb_id}_{chain_1_id}_{chain_2_id}.pt"
            else:
                expected_name = f"{pdb_id}_{chain_1_id}.pt"

            if expected_name in existing_files:
                n_found += 1
            else:
                n_missing += 1
                missing_records.append(row)
                if n_missing <= 100:
                    logger.warning(f"Missing: {expected_name}")

    # Step 3: Summary
    logger.info("=" * 60)
    logger.info(f"Total expected files : {n_total:,}")
    logger.info(f"Found                : {n_found:,}")
    logger.info(f"Missing              : {n_missing:,}")
    if n_total > 0:
        logger.info(f"Completeness         : {n_found / n_total * 100:.2f}%")
    logger.info("=" * 60)

    if n_missing > 100:
        logger.warning(
            f"Only first 100 missing files were logged above. "
            f"Total missing: {n_missing:,}"
        )

    # Step 4: Optionally write all missing records to file
    if missing_out and missing_records:
        logger.info(f"Writing {n_missing:,} missing records to: {missing_out}")
        with open(missing_out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in missing_records:
                writer.writerow(row)
        logger.info("Done writing missing records.")

    return n_missing


def main():
    parser = argparse.ArgumentParser(
        description="Check completeness of preprocessed .pt files against a TSV file."
    )
    parser.add_argument(
        "--pt_dir",
        required=True,
        help="Directory containing preprocessed .pt files.",
    )
    parser.add_argument(
        "--tsv_file",
        required=True,
        help="TSV file with columns: pdb_id, chain_1_id, chain_2_id.",
    )
    parser.add_argument(
        "--missing_out",
        default=None,
        help="Optional output path to write all missing file records (TSV format).",
    )
    args = parser.parse_args()

    # Validate inputs
    if not os.path.isdir(args.pt_dir):
        logger.error(f"Directory does not exist: {args.pt_dir}")
        sys.exit(1)
    if not os.path.isfile(args.tsv_file):
        logger.error(f"TSV file does not exist: {args.tsv_file}")
        sys.exit(1)

    n_missing = check_completeness(args.pt_dir, args.tsv_file, args.missing_out)

    sys.exit(0 if n_missing == 0 else 1)


if __name__ == "__main__":
    main()
