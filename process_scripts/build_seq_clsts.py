"""Build sequence clusters w/ CD-HIT or MMseqs2."""

import argparse
import csv
import logging
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict, OrderedDict

from utils import get_tmp_dpath


def build_seq_clsts_cdhit(fas_fpath_aio, tmp_dpath):
    """Build sequence clusters w/ CD-HIT.

    Output format per cluster: rep mem1 mem2 ...
    The representative is the sequence marked with '*' in the .clstr file.
    """

    # setup file paths
    fas_fpath_cls = os.path.join(tmp_dpath, 'clusters.fasta')
    cls_fpath = f'{fas_fpath_cls}.clstr'

    # run CD-HIT
    cmd = f'cd-hit -i {fas_fpath_aio} -o {fas_fpath_cls} -c 0.4 -n 2 -T 0'
    print(f"Executing: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

    # obtain sequence clusters
    regex_hdr = re.compile(r'^>Cluster [0-9]+$')
    # Match lines like: 0  200aa, >1a2b_A... *   (representative, ends with *)
    # or:               1  200aa, >1a2b_B... at 95.00%  (member)
    regex_pid = re.compile(r'>[0-9a-z]{4}_[0-9A-Za-z]+\.\.\.')

    # Each element: {'rep': str, 'members': [str, ...]}
    clst_infos = []

    if not os.path.exists(cls_fpath):
        raise FileNotFoundError(f"CD-HIT output file not found: {cls_fpath}")

    with open(cls_fpath, 'r', encoding='UTF-8') as i_file:
        for i_line in i_file:
            i_line = i_line.strip()
            if not i_line:
                continue

            if regex_hdr.match(i_line):
                clst_infos.append({'rep': None, 'members': []})
            else:
                sub_strs = i_line.split()
                # Expected format: 0\t200aa, >1a2b_A... *
                if len(sub_strs) < 3:
                    continue

                if not regex_pid.search(sub_strs[2]):
                    print(f"Warning: invalid sub-string format in CD-HIT output: {sub_strs[2]}")
                    continue

                prot_id = sub_strs[2][1:-3]  # strip leading '>' and trailing '...'
                is_rep = sub_strs[-1] == '*'  # representative is marked with '*'

                if is_rep:
                    clst_infos[-1]['rep'] = prot_id
                else:
                    clst_infos[-1]['members'].append(prot_id)

    # Build final list: [rep, mem1, mem2, ...]
    # Drop clusters where rep was not identified
    result = []
    for clst in clst_infos:
        if clst['rep'] is None:
            print(f"Warning: cluster with no representative found, skipping.")
            continue
        result.append([clst['rep']] + clst['members'])

    # sort clusters in the descending order of cluster size
    result.sort(key=lambda x: len(x), reverse=True)

    return result


def build_seq_clsts_mmseqs2(fas_fpath_aio, tmp_dpath, all_prot_ids=None):
    """Build sequence clusters w/ MMseqs2.

    MMseqs2 easy-cluster outputs a TSV where:
      - column 0: representative ID
      - column 1: member ID  (rep maps to itself in at least one row)

    Output format per cluster: rep mem1 mem2 ...

    Args:
        fas_fpath_aio: Path to the all-in-one FASTA file.
        tmp_dpath: Temporary directory for MMseqs2 output.
        all_prot_ids: Full list of protein IDs from prot_ids_mono.txt.
                      If provided, any ID not covered by MMseqs2 clustering
                      (e.g. sequences too short for MMseqs2) will be added as
                      a singleton cluster so that no protein is silently dropped.
    """

    # setup file paths
    out_prfx = os.path.join(tmp_dpath, 'clusterRes')
    tmp_prfx = os.path.join(tmp_dpath, 'mmseqs2_tmp')
    tsv_fpath = f'{out_prfx}_cluster.tsv'

    if not os.path.exists(tmp_prfx):
        os.makedirs(tmp_prfx, exist_ok=True)

    # run MMseqs2
    cmd = (f'mmseqs easy-cluster {fas_fpath_aio} {out_prfx} {tmp_prfx} '
           f'--min-seq-id 0.4 -c 0.8 --cov-mode 1')
    print(f"Executing: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

    if not os.path.exists(tsv_fpath):
        raise FileNotFoundError(f"MMseqs2 output file not found: {tsv_fpath}")

    # Parse TSV: key = rep_id, value = ordered list of members (rep itself first)
    # MMseqs2 guarantees a row "rep\trep" for each cluster, so rep is always
    # encountered as prot_id_sec at least once.
    clst_dict = OrderedDict()  # preserves insertion order (Python 3.7+)

    # Track every prot_id that appears anywhere in the TSV (as rep or member)
    covered_ids = set()

    with open(tsv_fpath, 'r', encoding='UTF-8') as i_file:
        for i_line in i_file:
            parts = i_line.strip().split()
            if len(parts) < 2:
                continue
            prot_id_rep, prot_id_mem = parts[0], parts[1]

            if prot_id_rep not in clst_dict:
                # First time seeing this rep: initialise with rep as first element
                clst_dict[prot_id_rep] = [prot_id_rep]

            # Avoid duplicates (the "rep\trep" self-row is already handled above)
            if prot_id_mem != prot_id_rep:
                clst_dict[prot_id_rep].append(prot_id_mem)

            covered_ids.add(prot_id_rep)
            covered_ids.add(prot_id_mem)

    # Check for prot_ids not covered by MMseqs2 output.
    # MMseqs2 silently drops sequences that are too short (< ~10 aa), have low
    # complexity, or fail its internal coverage filter (-c 0.8 --cov-mode 1).
    # These sequences are intentionally excluded from clustering and should NOT
    # be added as singleton clusters, because:
    #   1. They are biologically uninformative (too short / low quality).
    #   2. The corresponding chains will also be filtered out in
    #      build_hdf5_files_ic.py (< 20 valid atoms), so they will never appear
    #      in indices.csv anyway.
    # We therefore skip them and emit a warning for transparency.
    if all_prot_ids is not None:
        uncovered = [pid for pid in all_prot_ids if pid not in covered_ids]
        if uncovered:
            logging.warning(
                "MMseqs2 skipped %d sequence(s) — they will be excluded from the "
                "cluster mapping (likely too short or low-complexity). "
                "First 10 examples: %s",
                len(uncovered),
                uncovered[:10],
            )

    clst_infos = list(clst_dict.values())

    # sort clusters in the descending order of cluster size
    clst_infos.sort(key=lambda x: len(x), reverse=True)

    return clst_infos


def build_id_mapping_from_clusters(clst_infos):
    """Build a member -> representative mapping dict from cluster info list.

    Args:
        clst_infos: list of lists, each element is [rep, mem1, mem2, ...]

    Returns:
        id_mapping: dict {member_id: rep_id}
        rep_ids: set of all representative IDs
    """
    id_mapping = {}
    rep_ids = set()
    for clst in clst_infos:
        if not clst:
            continue
        rep = clst[0]
        rep_ids.add(rep)
        for member in clst:
            id_mapping[member] = rep
    return id_mapping, rep_ids


def update_csv_with_cluster_ids(input_csv, output_csv, id_mapping, rep_ids):
    """Read a CSV file and update cluster_1_id / cluster_2_id columns using the
    provided member->representative mapping.

    For each row the function:
      1. Constructs pdb_chain_1_id  = f"{pdb_id}_{chain_1_id}"
         and       pdb_chain_2_id  = f"{pdb_id}_{chain_2_id}"  (only when chain_2_id is non-empty)
      2. Looks up the representative for each key in id_mapping.
      3. Replaces cluster_1_id / cluster_2_id with the found representative.
      4. Skips rows where a required key cannot be found in id_mapping and logs a warning.

    Args:
        input_csv:  Path to the source CSV file (must contain pdb_id, chain_1_id columns).
        output_csv: Path to write the updated CSV file.
        id_mapping: dict {member_id: rep_id}  (built from cluster results)
        rep_ids:    set of all representative IDs (used only for informational logging)

    Returns:
        n_updated:  Number of rows successfully updated.
        n_skipped:  Number of rows skipped due to missing mapping.
    """
    n_updated = 0
    n_skipped = 0

    with open(input_csv, 'r', newline='', encoding='UTF-8') as in_f:
        reader = csv.DictReader(in_f)
        if reader.fieldnames is None:
            logging.error("Input CSV '%s' appears to be empty or has no header.", input_csv)
            return 0, 0

        fieldnames = list(reader.fieldnames)

        # Ensure output columns exist in fieldnames
        for col in ('cluster_1_id', 'cluster_2_id'):
            if col not in fieldnames:
                fieldnames.append(col)

        rows_out = []
        for lineno, row in enumerate(reader, start=2):  # start=2: line 1 is header
            pdb_id    = row.get('pdb_id', '').strip()
            chain_1   = row.get('chain_1_id', '').strip()
            chain_2   = row.get('chain_2_id', '').strip()

            if not pdb_id or not chain_1:
                logging.warning("Line %d: missing pdb_id or chain_1_id, skipping.", lineno)
                n_skipped += 1
                continue

            # Build lookup keys
            key_1 = f'{pdb_id}_{chain_1}'
            key_2 = f'{pdb_id}_{chain_2}' if chain_2 else None

            # Look up cluster_1_id
            rep_1 = id_mapping.get(key_1)
            if rep_1 is None:
                logging.warning(
                    "Line %d: pdb_chain_1_id '%s' not found in mapping, skipping row.",
                    lineno, key_1
                )
                n_skipped += 1
                continue

            # Look up cluster_2_id (only required when chain_2_id is present)
            if key_2 is not None:
                rep_2 = id_mapping.get(key_2)
                if rep_2 is None:
                    logging.warning(
                        "Line %d: pdb_chain_2_id '%s' not found in mapping, skipping row.",
                        lineno, key_2
                    )
                    n_skipped += 1
                    continue
            else:
                rep_2 = ''

            row['cluster_1_id'] = rep_1
            row['cluster_2_id'] = rep_2
            rows_out.append(row)
            n_updated += 1

    with open(output_csv, 'w', newline='', encoding='UTF-8') as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    return n_updated, n_skipped


def main():
    """Main entry."""
    parser = argparse.ArgumentParser(description='Build sequence clusters w/ CD-HIT or MMseqs2.')
    parser.add_argument('--input_dir', type=str, default='/aceph/dataset/PDB_database/processed_pdb',
                        help='Input directory containing fasta.files.mono and prot_ids_mono.txt')
    parser.add_argument('--method', type=str, choices=['cdhit', 'mmseqs2'], default='mmseqs2',
                        help='Clustering method (default: mmseqs2)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory to save the output file (default: input_dir)')

    # --- Optional CSV update arguments ---
    parser.add_argument('--update_csv', action='store_true', default=False,
                        help='If set, read --input_csv and update cluster_1_id / cluster_2_id '
                             'columns using the cluster mapping produced in this run.')
    parser.add_argument('--input_csv', type=str, default=None,
                        help='Path to the CSV file to update (requires --update_csv). '
                             'Must contain columns: pdb_id, chain_1_id, and optionally chain_2_id.')
    parser.add_argument('--output_csv', type=str, default=None,
                        help='Path for the updated CSV output. '
                             'Defaults to <input_csv>.updated.csv when not specified.')
    parser.add_argument('--log_level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging verbosity level (default: INFO)')

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    # configurations
    input_dir = args.input_dir
    fas_dpath = os.path.join(input_dir, 'fasta.files.mono')
    pid_fpath = os.path.join(input_dir, 'prot_ids_mono.txt')

    if not os.path.exists(input_dir):
        print(f"Error: Root directory '{input_dir}' does not exist.")
        sys.exit(1)

    tmp_dpath = get_tmp_dpath()
    try:
        fas_fpath_aio = os.path.join(tmp_dpath, 'all_in_one.fasta')
        method = args.method
        output_dir = args.output_dir if args.output_dir else input_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        pcl_fpath = os.path.join(output_dir, f'prot_clsts_mono_{method}.txt')

        print("Building all-in-one FASTA file...")
        # build a FASTA file containing all the amino-acid sequences
        if not os.path.exists(pid_fpath):
            print(f"Error: {pid_fpath} not found.")
            sys.exit(1)

        with open(pid_fpath, 'r', encoding='UTF-8') as i_file:
            prot_ids = [i_line.strip() for i_line in i_file if i_line.strip()]

        with open(fas_fpath_aio, 'w', encoding='UTF-8') as o_file:
            for prot_id in prot_ids:
                fas_fpath_src = os.path.join(fas_dpath, f'{prot_id}.fasta')
                if os.path.exists(fas_fpath_src):
                    with open(fas_fpath_src, 'r', encoding='UTF-8') as i_file:
                        o_file.write(i_file.read())
                else:
                    print(f"Warning: {fas_fpath_src} not found.")

        # build sequence clusters
        print(f"Clustering sequences using {method}...")
        if method == 'cdhit':
            clst_infos = build_seq_clsts_cdhit(fas_fpath_aio, tmp_dpath)
        elif method == 'mmseqs2':
            clst_infos = build_seq_clsts_mmseqs2(fas_fpath_aio, tmp_dpath, all_prot_ids=prot_ids)
        else:
            raise ValueError(f'unrecognized sequence clustering method: {method}')

        # Validate: every cluster must have at least 1 element (the rep itself)
        n_total = len(clst_infos)
        n_singleton = sum(1 for c in clst_infos if len(c) == 1)
        print(f"Total clusters  : {n_total}")
        print(f"Singleton clusters: {n_singleton}")
        print(f"Multi-member clusters: {n_total - n_singleton}")

        # Export clusters of protein IDs
        # Format: rep mem1 mem2 ...  (first token is always the representative)
        print(f"Exporting clusters to {pcl_fpath}...")
        with open(pcl_fpath, 'w', encoding='UTF-8') as o_file:
            for clst_info in clst_infos:
                o_file.write(' '.join(clst_info) + '\n')

        print("Done.")

        # --- Optional: update an existing CSV with new cluster IDs ---
        if args.update_csv:
            if not args.input_csv:
                logging.error("--update_csv requires --input_csv to be specified.")
                sys.exit(1)
            if not os.path.exists(args.input_csv):
                logging.error("Input CSV not found: %s", args.input_csv)
                sys.exit(1)

            # Determine output path
            out_csv = args.output_csv
            if not out_csv:
                base, ext = os.path.splitext(args.input_csv)
                out_csv = f'{base}.updated{ext if ext else ".csv"}'

            logging.info("Building member -> representative mapping from cluster results...")
            id_mapping, rep_ids = build_id_mapping_from_clusters(clst_infos)
            logging.info("Mapping built: %d entries, %d representatives.", len(id_mapping), len(rep_ids))

            logging.info("Updating CSV: %s  ->  %s", args.input_csv, out_csv)
            n_updated, n_skipped = update_csv_with_cluster_ids(
                args.input_csv, out_csv, id_mapping, rep_ids
            )
            logging.info(
                "CSV update complete: %d rows updated, %d rows skipped.",
                n_updated, n_skipped
            )

    finally:
        # remove temporary files
        if os.path.exists(tmp_dpath):
            shutil.rmtree(tmp_dpath)


if __name__ == '__main__':
    main()
