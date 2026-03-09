import pandas as pd
import os
import logging
import argparse


def check_leakage(train_csv, valid_csv, expected_ratio=0.05):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    if not os.path.exists(train_csv) or not os.path.exists(valid_csv):
        logging.error(f"Files not found: {train_csv} or {valid_csv}")
        return

    logging.info(f"Checking leakage between {train_csv} and {valid_csv}...")

    df_train = pd.read_csv(train_csv)
    df_valid = pd.read_csv(valid_csv)

    # --- Check 1: Cluster ID Leakage (Strict) ---
    logging.info("--- Check 1: Cluster ID Leakage ---")

    # Helper to extract all component cluster IDs
    def get_component_clusters(df):
        clusters = set()
        clusters.update(df[df['type'] == 'chain']['cluster_id'].dropna().unique())
        clusters.update(df[df['type'] == 'interface']['cluster_1_id'].dropna().unique())
        clusters.update(df[df['type'] == 'interface']['cluster_2_id'].dropna().unique())
        # Remove nan/empty
        return {str(x) for x in clusters if str(x) != 'nan' and x}

    train_clusters = get_component_clusters(df_train)
    valid_clusters = get_component_clusters(df_valid)

    overlap = train_clusters.intersection(valid_clusters)

    if overlap:
        logging.error(f"FAIL: Found {len(overlap)} overlapping component clusters between Train and Valid.")
        logging.error(f"Examples: {list(overlap)[:5]}")
    else:
        logging.info("PASS: No component cluster overlap detected.")

    # Check Interface combined cluster_id specifically
    train_interface_ids = set(df_train[df_train['type'] == 'interface']['cluster_id'].dropna().unique())
    valid_interface_ids = set(df_valid[df_valid['type'] == 'interface']['cluster_id'].dropna().unique())

    interface_overlap = train_interface_ids.intersection(valid_interface_ids)
    if interface_overlap:
        logging.error(f"FAIL: Found {len(interface_overlap)} overlapping Interface Cluster IDs.")
    else:
        logging.info("PASS: No Interface Cluster ID overlap detected.")

    # --- Check 2: Statistics & Ratio ---
    logging.info("\n--- Check 2: Statistics & Ratio ---")

    def get_stats(df, name):
        n_total = len(df)
        n_chain = len(df[df['type'] == 'chain'])
        n_interface = len(df[df['type'] == 'interface'])
        return n_total, n_chain, n_interface

    train_total, train_chain, train_interface = get_stats(df_train, "Train")
    valid_total, valid_chain, valid_interface = get_stats(df_valid, "Valid")

    total_samples = train_total + valid_total
    val_sample_ratio = valid_total / total_samples if total_samples > 0 else 0

    logging.info(f"Train Samples: {train_total} (Chain: {train_chain}, Interface: {train_interface})")
    logging.info(f"Valid Samples: {valid_total} (Chain: {valid_chain}, Interface: {valid_interface})")
    logging.info(f"Total Samples: {total_samples}")
    logging.info(f"Validation Sample Ratio: {val_sample_ratio:.4f} (Expected approx: {expected_ratio})")

    if valid_chain == 0:
        logging.warning("WARNING: Validation set has NO Chain samples.")
    if valid_interface == 0:
        logging.warning("WARNING: Validation set has NO Interface samples.")

    # --- Check 3: Group (Connected Component) Ratio ---
    logging.info("\n--- Check 3: Group (Connected Component) Analysis ---")

    # Reconstruct groups to verify group-level split
    # We need to combine train and valid to rebuild the graph
    df_all = pd.concat([df_train, df_valid])

    all_ids = set()
    all_ids.update(df_all[df_all['type'] == 'chain']['cluster_id'].dropna().unique())
    all_ids.update(df_all[df_all['type'] == 'interface']['cluster_1_id'].dropna().unique())
    all_ids.update(df_all[df_all['type'] == 'interface']['cluster_2_id'].dropna().unique())
    all_ids = {str(x) for x in all_ids if str(x) != 'nan' and x}

    parent = {cid: cid for cid in all_ids}

    def find(i):
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]

    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    # Union based on interfaces
    interface_df = df_all[df_all['type'] == 'interface']
    for _, row in interface_df.iterrows():
        c1 = str(row['cluster_1_id'])
        c2 = str(row['cluster_2_id'])
        if c1 in parent and c2 in parent:
            union(c1, c2)

    # Count groups
    groups = {}
    for cid in all_ids:
        root = find(cid)
        if root not in groups:
            groups[root] = set()
        groups[root].add(cid)

    logging.info(f"Total Reconstructed Groups: {len(groups)}")

    # Determine which groups are in valid
    valid_group_roots = set()
    train_group_roots = set()

    # Check where each group ended up
    # We check the clusters in valid set
    for cid in valid_clusters:
        if cid in parent:
            valid_group_roots.add(find(cid))

    for cid in train_clusters:
        if cid in parent:
            train_group_roots.add(find(cid))

    # Check for group overlap (should be none if cluster overlap is none, but good to verify)
    group_overlap = valid_group_roots.intersection(train_group_roots)
    if group_overlap:
        logging.error(f"FAIL: Found {len(group_overlap)} groups split between Train and Valid!")
    else:
        logging.info("PASS: No Group overlap detected.")

    n_valid_groups = len(valid_group_roots)
    n_total_groups = len(groups)
    val_group_ratio = n_valid_groups / n_total_groups if n_total_groups > 0 else 0

    logging.info(f"Validation Groups: {n_valid_groups}")
    logging.info(f"Validation Group Ratio: {val_group_ratio:.4f} (Target: {expected_ratio})")

    if abs(val_group_ratio - expected_ratio) > 0.05:
        logging.warning(f"Validation group ratio ({val_group_ratio:.4f}) deviates "
                        "significantly from target ({expected_ratio}).")
    else:
        logging.info("Validation group ratio is within reasonable range.")

    # --- Check 4: PDB ID Overlap (Informational) ---
    logging.info("\n--- Check 4: PDB ID Overlap (Info) ---")
    train_pdbs = set(df_train['pdb_id'].unique())
    valid_pdbs = set(df_valid['pdb_id'].unique())
    pdb_overlap = train_pdbs.intersection(valid_pdbs)

    if pdb_overlap:
        logging.info(f"Found {len(pdb_overlap)} overlapping PDB IDs (Expected behavior for split chains).")
    else:
        logging.info("No PDB ID overlap.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=str, default='/data/PDB_database/tFold/train.csv', help='Path to train.csv')
    parser.add_argument('--valid', type=str, default='/data/PDB_database/tFold/valid.csv', help='Path to valid.csv')
    parser.add_argument('--ratio', type=float, default=0.05, help='Expected validation ratio')
    args = parser.parse_args()

    check_leakage(args.train, args.valid, args.ratio)
