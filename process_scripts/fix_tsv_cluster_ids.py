"""Fix cluster_id fields in TSV files using the MMseqs2 cluster mapping.

The original pipeline may produce pseudo cluster_ids (i.e. "{pdb_id}_{chain_id}"
instead of the actual cluster representative) when the global mapping is not
properly propagated to worker processes.  This script reads existing TSV files,
replaces cluster_1_id / cluster_2_id with the correct cluster representative
from the MMseqs2 mapping file, recomputes the weight column, and writes
corrected TSV files.

Weight formula:
    weight = 1.0 / count(cluster_id_in_tsv)
where cluster_id_in_tsv is:
    - interface: ":".join(sorted([cluster_1_id, cluster_2_id]))
    - monomer:   cluster_1_id

Performance optimizations (vs. original version):
    - Two-pass streaming: pass 1 counts cluster_ids, pass 2 reads and writes
      line-by-line.  Memory usage is O(unique_clusters) instead of O(rows).
    - csv.reader instead of csv.DictReader for ~3x faster parsing.
    - Column indices resolved once from the header line.
    - Buffered I/O with 8 MB buffer size.

Usage:
    python fix_tsv_cluster_ids.py \\
        --mapping_file /path/to/prot_clsts_mono_mmseqs2.txt \\
        --interface_tsv /path/to/interface_residues.tsv \\
        --monomer_tsv /path/to/monomer_chains.tsv \\
        --all_monomer_tsv /path/to/monomer_chains_all.tsv \\
        [--csv_file /path/to/indices.csv] \\
        [--output_suffix _fixed] \\
        [--inplace]
"""

import os
import csv
import logging
import argparse
from collections import Counter

IO_BUFFER = 8 * 1024 * 1024  # 8 MB

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# ======================================================================
# Mapping loader
# ======================================================================

def load_mapping(mapping_fpath):
    """Load the MMseqs2 cluster mapping file.

    Each line: <representative> <member1> <member2> ...
    Returns:
        id_mapping: dict {member_id: representative_id}
        cluster_sizes: dict {representative_id: number_of_members}
    """
    id_mapping = {}
    cluster_sizes = {}

    if not os.path.exists(mapping_fpath):
        logging.error("Mapping file not found: %s", mapping_fpath)
        return id_mapping, cluster_sizes

    n_lines = 0
    n_singletons = 0

    with open(mapping_fpath, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue

            representative = parts[0]

            if len(parts) == 1:
                n_singletons += 1
                id_mapping[representative] = representative
                cluster_sizes[representative] = 1
                continue

            n_lines += 1
            for member in parts:
                if member in id_mapping:
                    logging.warning(
                        "Duplicate member '%s': previously mapped to '%s', "
                        "now overwritten to '%s'",
                        member, id_mapping[member], representative,
                    )
                id_mapping[member] = representative
            cluster_sizes[representative] = len(parts)

    logging.info("Mapping loaded from: %s", mapping_fpath)
    logging.info("  Multi-member clusters : %d", n_lines)
    logging.info("  Singleton clusters    : %d", n_singletons)
    logging.info("  Total members mapped  : %d", len(id_mapping))
    logging.info("  Total clusters        : %d", len(cluster_sizes))

    return id_mapping, cluster_sizes


# ======================================================================
# Helper: resolve column indices from a header row
# ======================================================================

def _col_index(header, name):
    """Return the column index for *name* in *header* list."""
    try:
        return header.index(name)
    except ValueError:
        raise KeyError(f"Column '{name}' not found in header: {header}")


def _make_interface_cluster_id(c1, c2):
    """Canonical interface cluster id (sorted pair joined by ':')."""
    if c1 <= c2:
        return c1 + ":" + c2
    return c2 + ":" + c1


def _make_pdb_chains(pdb_id, chains_str):
    """构造 pdb_chains 列值: {pdb_id}_{chains中逗号替换为下划线}."""
    return pdb_id + "_" + chains_str.replace(",", "_")


# ======================================================================
# Interface TSV
# ======================================================================

def fix_interface_tsv(tsv_fpath, id_mapping, output_fpath):
    """Fix cluster_1_id, cluster_2_id and weight in an interface TSV file.

    Two-pass approach:
        Pass 1 – Scan the file, resolve cluster ids, count occurrences.
        Pass 2 – Stream through the file again, replace columns and write.
    Memory: O(unique_cluster_pairs + missing_line_numbers).
    """
    if not os.path.exists(tsv_fpath):
        logging.warning("Interface TSV not found, skipping: %s", tsv_fpath)
        return

    logging.info("Processing interface TSV: %s", tsv_fpath)

    # --- Pass 1: count cluster ids, record lines to skip ---------------
    cluster_counts = Counter()
    skip_lines = set()          # 0-based data-line numbers to drop
    n_total = 0
    n_missing_1 = 0
    n_missing_2 = 0
    n_fixed_1 = 0
    n_fixed_2 = 0

    with open(tsv_fpath, "r", buffering=IO_BUFFER) as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)

        col_pdb = _col_index(header, "pdb_id")
        col_chains = _col_index(header, "chains")
        col_c1id = _col_index(header, "chain_1_id")
        col_c2id = _col_index(header, "chain_2_id")
        col_cl1 = _col_index(header, "cluster_1_id")
        col_cl2 = _col_index(header, "cluster_2_id")
        col_weight = _col_index(header, "weight")

        for idx, row in enumerate(reader):
            n_total += 1
            pdb_id = row[col_pdb]
            key1 = pdb_id + "_" + row[col_c1id]
            key2 = pdb_id + "_" + row[col_c2id]

            rep1 = id_mapping.get(key1)
            rep2 = id_mapping.get(key2)

            if rep1 is None or rep2 is None:
                skip_lines.add(idx)
                if rep1 is None:
                    n_missing_1 += 1
                if rep2 is None:
                    n_missing_2 += 1
                continue

            # Count for statistics (not yet written)
            if row[col_cl1] != rep1:
                n_fixed_1 += 1
            if row[col_cl2] != rep2:
                n_fixed_2 += 1

            cid = _make_interface_cluster_id(rep1, rep2)
            cluster_counts[cid] += 1

    n_kept = n_total - len(skip_lines)
    logging.info("  Pass 1 done – rows: %d, kept: %d, skipped: %d",
                 n_total, n_kept, len(skip_lines))

    # Pre-compute weight lookup: cluster_id -> weight string
    weight_lookup = {cid: str(1.0 / cnt) for cid, cnt in cluster_counts.items()}

    # --- Pass 2: stream read → write ----------------------------------
    with open(tsv_fpath, "r", buffering=IO_BUFFER) as fin, \
         open(output_fpath, "w", buffering=IO_BUFFER, newline="") as fout:

        reader = csv.reader(fin, delimiter="\t")
        writer = csv.writer(fout, delimiter="\t")

        header = next(reader)
        # 在首列插入 pdb_chains
        writer.writerow(["pdb_chains"] + header)

        for idx, row in enumerate(reader):
            if idx in skip_lines:
                continue

            pdb_id = row[col_pdb]
            rep1 = id_mapping[pdb_id + "_" + row[col_c1id]]
            rep2 = id_mapping[pdb_id + "_" + row[col_c2id]]

            row[col_cl1] = rep1
            row[col_cl2] = rep2

            cid = _make_interface_cluster_id(rep1, rep2)
            row[col_weight] = weight_lookup[cid]

            # 构造 pdb_chains 并作为首列
            pdb_chains = _make_pdb_chains(pdb_id, row[col_chains])
            writer.writerow([pdb_chains] + row)

    logging.info("  Total rows read     : %d", n_total)
    logging.info("  Rows kept           : %d", n_kept)
    logging.info("  Rows removed (no map): %d", len(skip_lines))
    logging.info("  cluster_1_id fixed  : %d", n_fixed_1)
    logging.info("  cluster_2_id fixed  : %d", n_fixed_2)
    logging.info("  chain_1 not in map  : %d", n_missing_1)
    logging.info("  chain_2 not in map  : %d", n_missing_2)
    logging.info("  Unique cluster_ids  : %d", len(cluster_counts))
    logging.info("  Output written to   : %s", output_fpath)

    _log_weight_distribution(weight_lookup, cluster_counts)


# ======================================================================
# Monomer TSV
# ======================================================================

def fix_monomer_tsv(tsv_fpath, id_mapping, output_fpath, label="monomer"):
    """Fix cluster_1_id and weight in a monomer TSV file (two-pass streaming)."""
    if not os.path.exists(tsv_fpath):
        logging.warning("%s TSV not found, skipping: %s", label, tsv_fpath)
        return

    logging.info("Processing %s TSV: %s", label, tsv_fpath)

    # --- Pass 1 --------------------------------------------------------
    cluster_counts = Counter()
    skip_lines = set()
    n_total = 0
    n_missing = 0
    n_fixed = 0

    with open(tsv_fpath, "r", buffering=IO_BUFFER) as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)

        col_pdb = _col_index(header, "pdb_id")
        col_chains = _col_index(header, "chains")
        col_c1id = _col_index(header, "chain_1_id")
        col_cl1 = _col_index(header, "cluster_1_id")
        col_weight = _col_index(header, "weight")

        for idx, row in enumerate(reader):
            n_total += 1
            key = row[col_pdb] + "_" + row[col_c1id]
            rep = id_mapping.get(key)

            if rep is None:
                skip_lines.add(idx)
                n_missing += 1
                continue

            if row[col_cl1] != rep:
                n_fixed += 1

            cluster_counts[rep] += 1

    n_kept = n_total - len(skip_lines)
    logging.info("  Pass 1 done – rows: %d, kept: %d, skipped: %d",
                 n_total, n_kept, len(skip_lines))

    weight_lookup = {cid: str(1.0 / cnt) for cid, cnt in cluster_counts.items()}

    # --- Pass 2 --------------------------------------------------------
    with open(tsv_fpath, "r", buffering=IO_BUFFER) as fin, \
         open(output_fpath, "w", buffering=IO_BUFFER, newline="") as fout:

        reader = csv.reader(fin, delimiter="\t")
        writer = csv.writer(fout, delimiter="\t")

        header = next(reader)
        # 在首列插入 pdb_chains
        writer.writerow(["pdb_chains"] + header)

        for idx, row in enumerate(reader):
            if idx in skip_lines:
                continue

            key = row[col_pdb] + "_" + row[col_c1id]
            rep = id_mapping[key]

            row[col_cl1] = rep
            row[col_weight] = weight_lookup[rep]

            # 构造 pdb_chains 并作为首列
            pdb_chains = _make_pdb_chains(row[col_pdb], row[col_chains])
            writer.writerow([pdb_chains] + row)

    logging.info("  Total rows read     : %d", n_total)
    logging.info("  Rows kept           : %d", n_kept)
    logging.info("  Rows removed (no map): %d", len(skip_lines))
    logging.info("  cluster_1_id fixed  : %d", n_fixed)
    logging.info("  chain not in map    : %d", n_missing)
    logging.info("  Unique cluster_ids  : %d", len(cluster_counts))
    logging.info("  Output written to   : %s", output_fpath)

    _log_weight_distribution(weight_lookup, cluster_counts)


# ======================================================================
# CSV (indices file)
# ======================================================================

def fix_csv(csv_fpath, id_mapping, output_fpath):
    """Fix cluster_id, cluster_1_id, cluster_2_id in the indices CSV file.

    This file is typically small, so a simple in-memory approach is fine.
    """
    if not os.path.exists(csv_fpath):
        logging.warning("CSV file not found, skipping: %s", csv_fpath)
        return

    logging.info("Processing indices CSV: %s", csv_fpath)

    rows = []
    with open(csv_fpath, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            rows.append(row)

    if not rows:
        logging.warning("  CSV is empty.")
        return

    n_fixed = 0
    n_missing = 0
    kept_rows = []

    for row in rows:
        pdb_id = row["pdb_id"]
        row_type = row["type"]

        if row_type == "chain":
            key = pdb_id + "_" + row["chain_1_id"]
            rep = id_mapping.get(key)
            if rep is None:
                n_missing += 1
                continue
            if row["cluster_1_id"] != rep:
                n_fixed += 1
            row["cluster_1_id"] = rep
            row["cluster_id"] = rep
            # chain 类型: chains = chain_1_id
            row["pdb_chains"] = _make_pdb_chains(pdb_id, row["chain_1_id"])

        elif row_type == "interface":
            key1 = pdb_id + "_" + row["chain_1_id"]
            key2 = pdb_id + "_" + row["chain_2_id"]
            rep1 = id_mapping.get(key1)
            rep2 = id_mapping.get(key2)
            if rep1 is None or rep2 is None:
                n_missing += 1
                continue
            if row["cluster_1_id"] != rep1 or row["cluster_2_id"] != rep2:
                n_fixed += 1
            row["cluster_1_id"] = rep1
            row["cluster_2_id"] = rep2
            row["cluster_id"] = _make_interface_cluster_id(rep1, rep2)
            # interface 类型: chains = chain_1_id,chain_2_id
            row["pdb_chains"] = _make_pdb_chains(pdb_id, row["chain_1_id"] + "," + row["chain_2_id"])

        kept_rows.append(row)

    # 将 pdb_chains 放在首列
    output_fieldnames = ["pdb_chains"] + fieldnames

    with open(output_fpath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output_fieldnames)
        writer.writeheader()
        for row in kept_rows:
            writer.writerow(row)

    logging.info("  Total rows read  : %d", len(rows))
    logging.info("  Rows kept        : %d", len(kept_rows))
    logging.info("  Rows fixed       : %d", n_fixed)
    logging.info("  Rows removed     : %d", len(rows) - len(kept_rows))
    logging.info("  Output written to: %s", output_fpath)


# ======================================================================
# Utilities
# ======================================================================

def _log_weight_distribution(weight_lookup, cluster_counts):
    """Log top-10 most common weight values."""
    # Expand: each cluster_id contributes `count` rows, all with the same weight
    weight_counter = Counter()
    for cid, cnt in cluster_counts.items():
        w = float(weight_lookup[cid])
        weight_counter[w] += cnt

    if weight_counter:
        logging.info("  Weight distribution (top 10):")
        for w, cnt in sorted(weight_counter.items(), key=lambda x: -x[1])[:10]:
            logging.info("    weight=%.6f : %d rows", w, cnt)


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Fix pseudo cluster_ids in TSV/CSV files using MMseqs2 mapping.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--mapping_file", type=str, required=True,
        help="Path to the MMseqs2 cluster mapping file (prot_clsts_mono_mmseqs2.txt).",
    )
    parser.add_argument(
        "--interface_tsv", type=str, default=None,
        help="Path to the interface_residues.tsv file.",
    )
    parser.add_argument(
        "--monomer_tsv", type=str, default=None,
        help="Path to the monomer_chains.tsv file.",
    )
    parser.add_argument(
        "--all_monomer_tsv", type=str, default=None,
        help="Path to the monomer_chains_all.tsv file.",
    )
    parser.add_argument(
        "--csv_file", type=str, default=None,
        help="Path to the indices.csv file (optional).",
    )
    parser.add_argument(
        "--output_suffix", type=str, default="_fixed",
        help="Suffix appended to output filenames (before extension). "
             "Ignored when --inplace is set.",
    )
    parser.add_argument(
        "--inplace", action="store_true", default=False,
        help="Overwrite original files in place (backup is NOT created).",
    )

    args = parser.parse_args()

    # Load mapping
    id_mapping, cluster_sizes = load_mapping(args.mapping_file)
    if not id_mapping:
        logging.error("No mapping loaded. Aborting.")
        return

    def out_path(original_path):
        if args.inplace:
            return original_path
        base, ext = os.path.splitext(original_path)
        return f"{base}{args.output_suffix}{ext}"

    # Fix each file
    if args.interface_tsv:
        fix_interface_tsv(args.interface_tsv, id_mapping, out_path(args.interface_tsv))

    if args.monomer_tsv:
        fix_monomer_tsv(args.monomer_tsv, id_mapping, out_path(args.monomer_tsv), label="monomer")

    if args.all_monomer_tsv:
        fix_monomer_tsv(
            args.all_monomer_tsv, id_mapping,
            out_path(args.all_monomer_tsv), label="all_monomer",
        )

    if args.csv_file:
        fix_csv(args.csv_file, id_mapping, out_path(args.csv_file))

    logging.info("All done.")


if __name__ == "__main__":
    main()
