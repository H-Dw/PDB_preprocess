import pandas as pd
import os
import random
import logging
import argparse

from utils import tfold_init


def ensure_pdb_chains_first(df):
    """确保 pdb_chains 列存在且位于首列。"""
    if 'pdb_chains' not in df.columns or len(df) == 0:
        return df
    cols = ['pdb_chains'] + [c for c in df.columns if c != 'pdb_chains']
    return df[cols]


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
    # When val_split_ratio is 0, skip validation group selection and return empty set
    if val_split_ratio <= 0:
        logging.info("val_split_ratio is 0, skipping validation group selection.")
        # Still need to build cluster_to_root mapping
        cluster_to_root = {}
        for root, clusters in groups.items():
            for c in clusters:
                cluster_to_root[c] = root
        return set(), cluster_to_root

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


def load_weight_maps(input_dir):
    """从 TSV 文件中加载 weight 映射表。

    Returns:
        chain_weight_map: dict of (pdb_id, chain_1_id) -> weight
        interface_weight_map: dict of (pdb_id, chain_1_id, chain_2_id) -> weight
    """
    chain_weight_map = {}
    interface_weight_map = {}

    monomer_path = os.path.join(input_dir, 'monomer_chains_fixed.tsv')
    interface_path = os.path.join(input_dir, 'interface_residues_fixed.tsv')

    if os.path.exists(monomer_path):
        logging.info(f"Loading weight from {monomer_path}...")
        monomer_df = pd.read_csv(monomer_path, sep='\t', dtype=str, usecols=['pdb_id', 'chain_1_id', 'weight'])
        for _, row in monomer_df.iterrows():
            key = (str(row['pdb_id']), str(row['chain_1_id']))
            chain_weight_map[key] = row['weight']
        logging.info(f"  Loaded {len(chain_weight_map)} chain weight entries.")

    if os.path.exists(interface_path):
        logging.info(f"Loading weight from {interface_path}...")
        intf_df = pd.read_csv(interface_path, sep='\t', dtype=str, usecols=['pdb_id', 'chain_1_id', 'chain_2_id', 'weight'])
        for _, row in intf_df.iterrows():
            key = (str(row['pdb_id']), str(row['chain_1_id']), str(row['chain_2_id']))
            interface_weight_map[key] = row['weight']
        logging.info(f"  Loaded {len(interface_weight_map)} interface weight entries.")

    return chain_weight_map, interface_weight_map


def build_output_csv(split_df, record_type, chain_weight_map, interface_weight_map, output_path):
    """构建并输出指定类型的 4 列 CSV 文件 (pdb_chains, pdb, chains, weight)。

    Args:
        split_df: 已拆分的 DataFrame（train 或 valid 的某一类型子集）
        record_type: 'chain' 或 'interface'
        chain_weight_map: chain 类型的 weight 映射
        interface_weight_map: interface 类型的 weight 映射
        output_path: 输出文件路径
    """
    if len(split_df) == 0:
        # 输出空文件（仅 header）
        pd.DataFrame(columns=['pdb_chains', 'pdb', 'chains', 'weight']).to_csv(output_path, index=False)
        logging.info(f"  {os.path.basename(output_path)}: 0 rows (empty)")
        return

    rows = []
    missing_weight_count = 0

    for _, row in split_df.iterrows():
        pdb_id = str(row['pdb_id'])
        chain_1_id = str(row['chain_1_id']) if pd.notna(row.get('chain_1_id')) else ''

        if record_type == 'chain':
            # chains 列仅由 chain_1_id 构成
            chains_val = chain_1_id
            # 从 chain_weight_map 查找 weight
            weight = chain_weight_map.get((pdb_id, chain_1_id), '')
        else:
            # chains 列由 chain_1_id,chain_2_id 构成
            chain_2_id = str(row['chain_2_id']) if pd.notna(row.get('chain_2_id')) else ''
            chains_val = f"{chain_1_id},{chain_2_id}"
            # 从 interface_weight_map 查找 weight
            weight = interface_weight_map.get((pdb_id, chain_1_id, chain_2_id), '')

        if weight == '':
            missing_weight_count += 1

        # pdb_chains 列：直接从原数据取（如存在），否则重新构造
        if 'pdb_chains' in row and pd.notna(row['pdb_chains']):
            pdb_chains = str(row['pdb_chains'])
        else:
            pdb_chains = pdb_id + '_' + chains_val.replace(',', '_')

        rows.append({
            'pdb_chains': pdb_chains,
            'pdb': pdb_id,
            'chains': chains_val,
            'weight': weight,
        })

    out_df = pd.DataFrame(rows, columns=['pdb_chains', 'pdb', 'chains', 'weight'])
    out_df.to_csv(output_path, index=False)

    logging.info(f"  {os.path.basename(output_path)}: {len(out_df)} rows"
                 + (f" ({missing_weight_count} missing weight)" if missing_weight_count > 0 else ""))


def extract_related_tsv(train_df, valid_df, input_dir, output_dir):
    """Extract corresponding rows from monomer_chains_fixed.tsv and interface_residues_fixed.tsv for train/valid splits.

    Matching logic:
    - monomer_chains_fixed.tsv: Match records with type='chain' via (pdb_id, chain_1_id)
    - interface_residues_fixed.tsv: Match records with type='interface' via (pdb_id, chain_1_id, chain_2_id)
    """
    monomer_path = os.path.join(input_dir, 'monomer_chains_fixed.tsv')
    interface_path = os.path.join(input_dir, 'interface_residues_fixed.tsv')

    has_monomer = os.path.exists(monomer_path)
    has_interface = os.path.exists(interface_path)

    if not has_monomer and not has_interface:
        logging.info("monomer_chains_fixed.tsv or interface_residues_fixed.tsv not found, skipping TSV extraction.")
        return

    # Build matching key sets for train/valid
    def build_chain_keys(df):
        """Extract (pdb_id, chain_1_id) key set for type='chain' records from split df"""
        chain_rows = df[df['type'] == 'chain'] if 'type' in df.columns and len(df) > 0 else pd.DataFrame()
        if len(chain_rows) == 0:
            return set()
        return set(zip(chain_rows['pdb_id'].astype(str), chain_rows['chain_1_id'].astype(str)))

    def build_interface_keys(df):
        """Extract (pdb_id, chain_1_id, chain_2_id) key set for type='interface' records from split df"""
        intf_rows = df[df['type'] == 'interface'] if 'type' in df.columns and len(df) > 0 else pd.DataFrame()
        if len(intf_rows) == 0:
            return set()
        return set(zip(
            intf_rows['pdb_id'].astype(str),
            intf_rows['chain_1_id'].astype(str),
            intf_rows['chain_2_id'].astype(str)
        ))

    train_chain_keys = build_chain_keys(train_df)
    valid_chain_keys = build_chain_keys(valid_df)
    train_interface_keys = build_interface_keys(train_df)
    valid_interface_keys = build_interface_keys(valid_df)

    # Process monomer_chains_fixed.tsv
    if has_monomer:
        logging.info(f"Reading {monomer_path}...")
        monomer_df = pd.read_csv(monomer_path, sep='\t', dtype=str)
        logging.info(f"monomer_chains total rows: {len(monomer_df)}")

        # Build matching key columns
        monomer_keys = list(zip(monomer_df['pdb_id'], monomer_df['chain_1_id']))

        train_mask = [k in train_chain_keys for k in monomer_keys]
        valid_mask = [k in valid_chain_keys for k in monomer_keys]

        train_monomer = monomer_df[train_mask]
        valid_monomer = monomer_df[valid_mask]

        train_monomer = ensure_pdb_chains_first(train_monomer)
        valid_monomer = ensure_pdb_chains_first(valid_monomer)

        train_monomer_path = os.path.join(output_dir, 'train_monomer_chains.tsv')
        valid_monomer_path = os.path.join(output_dir, 'valid_monomer_chains.tsv')

        train_monomer.to_csv(train_monomer_path, sep='\t', index=False)
        valid_monomer.to_csv(valid_monomer_path, sep='\t', index=False)

        logging.info(f"train_monomer_chains.tsv: {len(train_monomer)} rows -> {train_monomer_path}")
        logging.info(f"valid_monomer_chains.tsv: {len(valid_monomer)} rows -> {valid_monomer_path}")

    # Process interface_residues_fixed.tsv
    if has_interface:
        logging.info(f"Reading {interface_path}...")
        intf_df = pd.read_csv(interface_path, sep='\t', dtype=str)
        logging.info(f"interface_residues total rows: {len(intf_df)}")

        # Build matching key columns
        intf_keys = list(zip(intf_df['pdb_id'], intf_df['chain_1_id'], intf_df['chain_2_id']))

        train_mask = [k in train_interface_keys for k in intf_keys]
        valid_mask = [k in valid_interface_keys for k in intf_keys]

        train_intf = intf_df[train_mask]
        valid_intf = intf_df[valid_mask]

        train_intf = ensure_pdb_chains_first(train_intf)
        valid_intf = ensure_pdb_chains_first(valid_intf)

        train_intf_path = os.path.join(output_dir, 'train_interface_residues.tsv')
        valid_intf_path = os.path.join(output_dir, 'valid_interface_residues.tsv')

        train_intf.to_csv(train_intf_path, sep='\t', index=False)
        valid_intf.to_csv(valid_intf_path, sep='\t', index=False)

        logging.info(f"train_interface_residues.tsv: {len(train_intf)} rows -> {train_intf_path}")
        logging.info(f"valid_interface_residues.tsv: {len(valid_intf)} rows -> {valid_intf_path}")


def build_splits(indices_csv_path, output_dir, cutoff_date='2021-09-30', val_split_ratio=0.00, seed=42):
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

    # 5. Load weight maps from TSV files
    input_dir = os.path.dirname(indices_csv_path)
    chain_weight_map, interface_weight_map = load_weight_maps(input_dir)

    # 6. Export type-separated CSV files (4 columns: pdb_chains, pdb, chains, weight)
    os.makedirs(output_dir, exist_ok=True)
    logging.info("Exporting type-separated CSV files...")

    # 按类型拆分 train 和 valid
    if len(train_df) > 0 and 'type' in train_df.columns:
        train_chain_df = train_df[train_df['type'] == 'chain']
        train_interface_df = train_df[train_df['type'] == 'interface']
    else:
        train_chain_df = pd.DataFrame()
        train_interface_df = pd.DataFrame()

    if len(valid_df) > 0 and 'type' in valid_df.columns:
        valid_chain_df = valid_df[valid_df['type'] == 'chain']
        valid_interface_df = valid_df[valid_df['type'] == 'interface']
    else:
        valid_chain_df = pd.DataFrame()
        valid_interface_df = pd.DataFrame()

    # 输出 chain 类型 CSV
    build_output_csv(train_chain_df, 'chain', chain_weight_map, interface_weight_map,
                     os.path.join(output_dir, 'train_chain.csv'))
    build_output_csv(valid_chain_df, 'chain', chain_weight_map, interface_weight_map,
                     os.path.join(output_dir, 'valid_chain.csv'))

    # 输出 interface 类型 CSV
    build_output_csv(train_interface_df, 'interface', chain_weight_map, interface_weight_map,
                     os.path.join(output_dir, 'train_interface.csv'))
    build_output_csv(valid_interface_df, 'interface', chain_weight_map, interface_weight_map,
                     os.path.join(output_dir, 'valid_interface.csv'))

    logging.info(f"Type-separated CSV files saved to {output_dir}")

    # 7. Extract related TSV files (monomer_chains and interface_residues)
    extract_related_tsv(train_df, valid_df, input_dir, output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='/aceph/dataset/PDB_database/processed_pdb_5A/indices.csv', help='Path to indices.csv')
    parser.add_argument('--output', type=str, default='/aceph/dataset/PDB_database/processed_pdb_5A', help='Output directory')
    parser.add_argument('--cutoff_date', type=str, default='2021-09-30', help='Cutoff date for training data')
    parser.add_argument('--val_split_ratio', type=float, default=0.00,
                        help='Ratio of groups to use for validation (default: 0.00)')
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
