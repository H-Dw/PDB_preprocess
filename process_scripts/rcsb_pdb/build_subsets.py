import pandas as pd
import os
import random
import logging
import argparse

from tfold.utils import tfold_init


def clean_id(x):
    """Normalize ID to string, handling floats ending in .0 and NaNs."""
    if pd.isna(x):
        return None
    s = str(x)
    if s.endswith('.0'):
        return s[:-2]
    if s.lower() == 'nan':
        return None
    return s


def filter_data(df, cutoff_date):
    """Filter data by release date and basic validity."""
    logging.info(f"Filtering by date <= {cutoff_date}...")
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    cutoff = pd.to_datetime(cutoff_date)
    df = df[df['release_date'] <= cutoff]

    # Ensure assembly_id is present (not NaN and not empty string)
    df = df[df['assembly_id'].notna() & (df['assembly_id'] != '')]

    # Ensure resolution is numeric
    df['resolution'] = pd.to_numeric(df['resolution'], errors='coerce')

    # Normalize IDs
    logging.info("Normalizing Cluster IDs...")
    for col in ['cluster_id', 'cluster_1_id', 'cluster_2_id']:
        if col in df.columns:
            df[col] = df[col].apply(clean_id)

    # Filter out records with missing cluster IDs
    valid_chain = (df['type'] == 'chain') & (df['cluster_id'].notna())
    valid_interface = (df['type'] == 'interface') & (df['cluster_1_id'].notna()) & (df['cluster_2_id'].notna())
    df = df[valid_chain | valid_interface]

    logging.info(f"Records after filtering: {len(df)}")
    return df


def build_cluster_groups(df):
    """Group clusters using Union-Find based on interfaces."""
    # Collect all unique cluster IDs
    all_cluster_ids = set()
    all_cluster_ids.update(df[df['type'] == 'chain']['cluster_id'].dropna().unique())
    all_cluster_ids.update(df[df['type'] == 'interface']['cluster_1_id'].dropna().unique())
    all_cluster_ids.update(df[df['type'] == 'interface']['cluster_2_id'].dropna().unique())
    all_cluster_ids = {x for x in all_cluster_ids if x and str(x) != 'nan'}

    # Initialize Union-Find structure
    parent = {cid: cid for cid in all_cluster_ids}

    def find(i):
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]

    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    # Union clusters linked by interfaces
    logging.info("Building connected components from interfaces...")
    interface_df = df[df['type'] == 'interface']
    for _, row in interface_df.iterrows():
        c1 = row['cluster_1_id']
        c2 = row['cluster_2_id']
        if c1 in parent and c2 in parent:
            union(c1, c2)

    # Group clusters by their root parent
    groups = {}  # root_id -> set of cluster_ids
    for cid in all_cluster_ids:
        root = find(cid)
        if root not in groups:
            groups[root] = set()
        groups[root].add(cid)

    return groups, parent, find


def select_validation_groups(groups, df, val_split_ratio):
    """Select groups for validation based on size and resolution, ensuring coverage of interfaces."""
    # Pre-calculate cluster_id -> root map for fast lookup
    cluster_to_root = {}
    for root, clusters in groups.items():
        for c in clusters:
            cluster_to_root[c] = root

    # Calculate group stats
    group_stats = {root: {'size': 0, 'has_high_res': False, 'has_interface': False} for root in groups}

    for _, row in df.iterrows():
        root = None
        if row['type'] == 'chain':
            cid = row['cluster_id']
            root = cluster_to_root.get(cid)
        elif row['type'] == 'interface':
            c1 = row['cluster_1_id']
            root = cluster_to_root.get(c1)  # c1 and c2 are in same group
            if root is not None:
                group_stats[root]['has_interface'] = True

        if root is not None:
            group_stats[root]['size'] += 1
            res = row['resolution']
            if (res != -1.0) and (res < 3.0) and (not pd.isna(res)):
                group_stats[root]['has_high_res'] = True

    # Filter candidates: Must have high-res data
    chain_candidates = []
    interface_candidates = []

    for root, stats in group_stats.items():
        if stats['has_high_res']:
            if stats['has_interface']:
                interface_candidates.append((root, stats['size']))
            else:
                chain_candidates.append((root, stats['size']))

    logging.info(f"Groups with high-res (<3.0A): {len(chain_candidates) + len(interface_candidates)}")
    logging.info(f"  - Chain-only groups: {len(chain_candidates)}")
    logging.info(f"  - Interface-containing groups: {len(interface_candidates)}")

    # Sort candidates by size (ascending)
    chain_candidates.sort(key=lambda x: x[1])
    interface_candidates.sort(key=lambda x: x[1])

    # Calculate target counts
    total_groups = len(groups)
    target_val_count = int(total_groups * val_split_ratio)
    if target_val_count < 1:
        target_val_count = 1

    logging.info(f"Target validation groups: {target_val_count} (Ratio: {val_split_ratio})")

    # Stratified sampling
    total_candidates = len(chain_candidates) + len(interface_candidates)
    if total_candidates == 0:
        logging.warning("No eligible candidates found for validation set.")
        return set(), cluster_to_root

    if target_val_count >= total_candidates:
        logging.warning(f"Target count ({target_val_count}) >= candidates ({total_candidates}). Using all candidates.")
        val_group_roots = set([x[0] for x in chain_candidates] + [x[0] for x in interface_candidates])
    else:
        # Determine split based on availability
        # We want to ensure interfaces are represented.
        # Let's try to maintain the natural ratio of candidates, but ensure at least some interfaces if available.
        if len(interface_candidates) > 0:
            interface_ratio = len(interface_candidates) / total_candidates
            target_interface = int(target_val_count * interface_ratio)
            # Ensure at least 1 interface group if possible and ratio yields 0
            if target_interface == 0:
                target_interface = 1
        else:
            target_interface = 0
        
        target_chain = target_val_count - target_interface
        
        # Adjust if we don't have enough chain candidates (unlikely but possible)
        if target_chain > len(chain_candidates):
            target_chain = len(chain_candidates)
            target_interface = target_val_count - target_chain # Take more interfaces
        
        # Adjust if we don't have enough interface candidates (e.g. if we forced more)
        if target_interface > len(interface_candidates):
            target_interface = len(interface_candidates)
            target_chain = target_val_count - target_interface

        selected_roots = []
        selected_roots.extend([x[0] for x in interface_candidates[:target_interface]])
        selected_roots.extend([x[0] for x in chain_candidates[:target_chain]])
        
        val_group_roots = set(selected_roots)
        
        # Log selection details
        sel_chains = [x for x in chain_candidates[:target_chain]]
        sel_interfaces = [x for x in interface_candidates[:target_interface]]
        
        chain_size_range = f"{sel_chains[0][1]}-{sel_chains[-1][1]}" if sel_chains else "N/A"
        interface_size_range = f"{sel_interfaces[0][1]}-{sel_interfaces[-1][1]}" if sel_interfaces else "N/A"
        
        logging.info(f"Selected {len(val_group_roots)} groups.")
        logging.info(f"  - Chain-only: {len(sel_chains)} (Size range: {chain_size_range})")
        logging.info(f"  - With-Interface: {len(sel_interfaces)} (Size range: {interface_size_range})")

    return val_group_roots, cluster_to_root


def split_dataframe(df, val_group_roots, cluster_to_root):
    """Split dataframe into train and valid sets.
    For validation groups, select only ONE representative per group.
    """
    train_rows = []
    # Group validation candidates by root
    valid_candidates = {}  # root -> list of rows
    dropped_low_res_valid = 0

    for _, row in df.iterrows():
        res = row['resolution']
        is_high_res = (res != -1.0) and (res < 3.0) and (not pd.isna(res))

        root = None
        if row['type'] == 'chain':
            cid = row['cluster_id']
            root = cluster_to_root.get(cid)
        elif row['type'] == 'interface':
            c1 = row['cluster_1_id']
            root = cluster_to_root.get(c1)

        if root in val_group_roots:
            if is_high_res:
                if root not in valid_candidates:
                    valid_candidates[root] = []
                valid_candidates[root].append(row)
            else:
                dropped_low_res_valid += 1
        else:
            train_rows.append(row)

    # Select one representative per validation group
    valid_rows = []
    for root, rows in valid_candidates.items():
        # Sort by type (interface preferred) and resolution
        # type: interface=0, chain=1
        # resolution: ascending
        def sort_key(r):
            type_prio = 0 if r['type'] == 'interface' else 1
            return (type_prio, r['resolution'])

        rows.sort(key=sort_key)
        valid_rows.append(rows[0])

    return pd.DataFrame(train_rows), pd.DataFrame(valid_rows), dropped_low_res_valid


def build_splits(indices_csv_path, output_dir, cutoff_date='2021-09-30', val_split_ratio=0.05, seed=42):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    random.seed(seed)

    if not os.path.exists(indices_csv_path):
        logging.error(f"Input file not found: {indices_csv_path}")
        return

    logging.info(f"Reading {indices_csv_path}...")
    df = pd.read_csv(indices_csv_path)
    logging.info(f"Total records: {len(df)}")

    # 1. Filter
    df = filter_data(df, cutoff_date)

    # 2. Cluster
    groups, _, _ = build_cluster_groups(df)
    logging.info(f"Total connected groups: {len(groups)}")

    # 3. Select Validation Groups
    val_group_roots, cluster_to_root = select_validation_groups(groups, df, val_split_ratio)

    # 4. Split
    train_df, valid_df, dropped = split_dataframe(df, val_group_roots, cluster_to_root)

    logging.info(f"Split complete.")
    logging.info(f"Train records: {len(train_df)}")
    logging.info(f"Valid records: {len(valid_df)}")
    logging.info(f"Dropped records (low res in valid groups): {dropped}")

    # 5. Export
    os.makedirs(output_dir, exist_ok=True)
    train_csv_path = os.path.join(output_dir, 'train.csv')
    valid_csv_path = os.path.join(output_dir, 'valid.csv')

    train_df.to_csv(train_csv_path, index=False)
    valid_df.to_csv(valid_csv_path, index=False)

    logging.info(f"Saved train set to {train_csv_path}")
    logging.info(f"Saved valid set to {valid_csv_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='/data/PDB_database/tFold/indices.csv', help='Path to indices.csv')
    parser.add_argument('--output', type=str, default='/data/PDB_database/tFold', help='Output directory')
    parser.add_argument('--cutoff_date', type=str, default='2021-09-30', help='Cutoff date for training data')
    parser.add_argument('--val_split_ratio', type=float, default=0.05,
                        help='Ratio of groups to use for validation (default: 0.05)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    # initialization
    tfold_init(verb_levl='DEBUG')

    build_splits(
        indices_csv_path=args.input,
        output_dir=args.output,
        cutoff_date=args.cutoff_date,
        val_split_ratio=args.val_split_ratio,
        seed=args.seed
    )
