import pandas as pd
import os
import random
import logging
import argparse

from utils import tfold_init


def _make_cluster_id(row):
    """生成统一的 cluster_id。

    与 fix_tsv_cluster_ids.py 保持一致:
    - chain: cluster_1_id
    - interface: sorted([cluster_1_id, cluster_2_id]) 用 ':' 连接

    所有用途（Union-Find 映射、weight 计算）均使用此统一格式。
    """
    if row['type'] == 'interface':
        c1 = str(row['cluster_1_id'])
        c2 = str(row['cluster_2_id'])
        if c1 <= c2:
            return c1 + ':' + c2
        return c2 + ':' + c1
    else:
        return str(row['cluster_1_id'])


def recompute_weight(df):
    """在当前数据集上重新计算 weight 列。

    weight = 1.0 / count(cluster_id)
    cluster_id 已在 load_tsv_data / filter_data 中统一为 sorted 格式，
    与 fix_tsv_cluster_ids.py 的计算方式一致。

    Args:
        df: 需要重新计算 weight 的 DataFrame

    Returns:
        重新计算 weight 后的 DataFrame
    """
    if len(df) == 0:
        return df

    df = df.copy()
    # 直接使用 cluster_id 列统计（已经是 sorted 格式）
    cid_counts = df['cluster_id'].value_counts()
    # 计算 weight = 1.0 / count
    df['weight'] = df['cluster_id'].map(lambda cid: 1.0 / cid_counts[cid])

    logging.info(f"  Recomputed weight for {len(df)} rows, "
                 f"{len(cid_counts)} unique cluster_ids.")
    return df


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


def load_tsv_data(monomer_tsv_path, interface_tsv_path):
    """从 monomer TSV 和 interface TSV 读取数据并合并。

    自动添加 type 列（chain / interface），并为所有数据补充 cluster_id 列。
    - chain: cluster_id = cluster_1_id
    - interface: cluster_id = sorted(cluster_1_id, cluster_2_id) 用 ':' 连接

    Args:
        monomer_tsv_path: monomer TSV 文件的完整路径
        interface_tsv_path: interface TSV 文件的完整路径

    Returns:
        合并后的 DataFrame
    """
    frames = []

    if monomer_tsv_path and os.path.exists(monomer_tsv_path):
        logging.info(f"Loading monomer data from {monomer_tsv_path}...")
        monomer_df = pd.read_csv(monomer_tsv_path, sep='\t', dtype=str)
        monomer_df['type'] = 'chain'
        # monomer: cluster_id = cluster_1_id
        monomer_df['cluster_id'] = monomer_df['cluster_1_id']
        logging.info(f"  Loaded {len(monomer_df)} monomer records.")
        frames.append(monomer_df)
    else:
        logging.warning(f"Monomer TSV not found: {monomer_tsv_path}")

    if interface_tsv_path and os.path.exists(interface_tsv_path):
        logging.info(f"Loading interface data from {interface_tsv_path}...")
        interface_df = pd.read_csv(interface_tsv_path, sep='\t', dtype=str)
        interface_df['type'] = 'interface'
        # interface: cluster_id = sorted(cluster_1_id, cluster_2_id) 用 ':' 连接
        interface_df['cluster_id'] = interface_df.apply(_make_cluster_id, axis=1)
        logging.info(f"  Loaded {len(interface_df)} interface records.")
        frames.append(interface_df)
    else:
        logging.warning(f"Interface TSV not found: {interface_tsv_path}")

    if not frames:
        logging.error("No TSV data files found!")
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True, sort=False)
    logging.info(f"Total combined records: {len(df)}")
    return df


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
    for col in ['cluster_1_id', 'cluster_2_id']:
        if col in df.columns:
            df[col] = df[col].apply(clean_id)

    # 基于规范化后的原子 ID 重新生成 cluster_id（统一使用 sorted 格式）
    df['cluster_id'] = df.apply(_make_cluster_id, axis=1)

    # Filter out records with missing cluster IDs
    # chain: cluster_1_id 必须存在
    # interface: cluster_1_id 和 cluster_2_id 都必须存在
    valid_chain = (df['type'] == 'chain') & (df['cluster_1_id'].notna())
    valid_interface = (df['type'] == 'interface') & (df['cluster_1_id'].notna()) & (df['cluster_2_id'].notna())
    df = df[valid_chain | valid_interface]

    logging.info(f"Records after filtering: {len(df)}")
    return df


def build_cluster_groups(df):
    """Group clusters using Union-Find based on interfaces.

    Union-Find 在原子 cluster ID (cluster_1_id, cluster_2_id) 上操作。
    返回的 cluster_to_root 映射同时包含原子 ID 和复合 cluster_id 的映射。
    """
    # Collect all unique atomic cluster IDs
    all_cluster_ids = set()
    all_cluster_ids.update(df[df['type'] == 'chain']['cluster_1_id'].dropna().unique())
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
    groups = {}  # root_id -> set of atomic cluster_ids
    for cid in all_cluster_ids:
        root = find(cid)
        if root not in groups:
            groups[root] = set()
        groups[root].add(cid)

    # 构建 cluster_to_root 映射：同时包含原子 ID 和复合 cluster_id
    cluster_to_root = {}
    for cid in all_cluster_ids:
        cluster_to_root[cid] = find(cid)

    # 为 interface 的复合 cluster_id 也注册映射
    for _, row in interface_df.iterrows():
        c1 = row['cluster_1_id']
        composite_id = row['cluster_id']  # "cluster_1_id:cluster_2_id"
        if c1 in cluster_to_root:
            cluster_to_root[composite_id] = cluster_to_root[c1]

    return groups, cluster_to_root


def select_validation_groups(groups, df, val_split_ratio):
    """Select groups for validation based on size and resolution, ensuring coverage of interfaces."""
    # When val_split_ratio is 0, skip validation group selection and return empty set
    if val_split_ratio <= 0:
        logging.info("val_split_ratio is 0, skipping validation group selection.")
        # 仍需从 build_cluster_groups 获取 cluster_to_root，但此处已由外部传入
        # 为兼容，重建一份简单映射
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
        cid = row.get('cluster_id')
        if row['type'] == 'chain':
            root = cluster_to_root.get(cid)
        elif row['type'] == 'interface':
            # 对于 interface，复合 cluster_id 可能不在简单的 cluster_to_root 映射中，
            # 回退到通过 cluster_1_id 查找（c1 和 c2 必定在同一 group 中）
            root = cluster_to_root.get(cid)
            if root is None:
                root = cluster_to_root.get(row['cluster_1_id'])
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

        # 统一通过 cluster_id 查找 root
        cid = row.get('cluster_id')
        root = cluster_to_root.get(cid)
        # 回退：如果复合 ID 未命中，尝试 cluster_1_id
        if root is None and row.get('type') == 'interface':
            root = cluster_to_root.get(row.get('cluster_1_id'))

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


def build_output_csv(split_df, record_type, output_path):
    """构建并输出指定类型的 4 列 CSV 文件 (pdb_chains, pdb, chains, weight)。

    直接从 DataFrame 中读取 weight 列，不再依赖外部 weight 映射。

    Args:
        split_df: 已拆分的 DataFrame（train 或 valid 的某一类型子集）
        record_type: 'chain' 或 'interface'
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
            chains_val = chain_1_id
        else:
            chain_2_id = str(row['chain_2_id']) if pd.notna(row.get('chain_2_id')) else ''
            chains_val = f"{chain_1_id},{chain_2_id}"

        # 直接从 DataFrame 行中读取 weight
        weight = str(row['weight']) if pd.notna(row.get('weight')) and str(row.get('weight', '')) != '' else ''
        if weight == '' or weight == 'nan':
            weight = ''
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


def extract_related_tsv(train_df, valid_df, output_dir):
    """从已拆分的 DataFrame 中直接输出 monomer_chains 和 interface_residues 的 TSV 文件。

    不再需要回查原始 TSV 文件，因为数据本身就来自 TSV。
    """
    # 分离 chain 和 interface 类型
    if len(train_df) > 0 and 'type' in train_df.columns:
        train_chain = train_df[train_df['type'] == 'chain'].copy()
        train_intf = train_df[train_df['type'] == 'interface'].copy()
    else:
        train_chain = pd.DataFrame()
        train_intf = pd.DataFrame()

    if len(valid_df) > 0 and 'type' in valid_df.columns:
        valid_chain = valid_df[valid_df['type'] == 'chain'].copy()
        valid_intf = valid_df[valid_df['type'] == 'interface'].copy()
    else:
        valid_chain = pd.DataFrame()
        valid_intf = pd.DataFrame()

    # 输出 monomer chains TSV
    for label, df_part in [('train', train_chain), ('valid', valid_chain)]:
        out = ensure_pdb_chains_first(df_part)
        out_path = os.path.join(output_dir, f'{label}_monomer_chains.tsv')
        out.to_csv(out_path, sep='\t', index=False)
        logging.info(f"{label}_monomer_chains.tsv: {len(out)} rows -> {out_path}")

    # 输出 interface residues TSV
    for label, df_part in [('train', train_intf), ('valid', valid_intf)]:
        out = ensure_pdb_chains_first(df_part)
        out_path = os.path.join(output_dir, f'{label}_interface_residues.tsv')
        out.to_csv(out_path, sep='\t', index=False)
        logging.info(f"{label}_interface_residues.tsv: {len(out)} rows -> {out_path}")


def build_splits(monomer_tsv_path, interface_tsv_path, output_dir, cutoff_date='2021-09-30', val_split_ratio=0.00, seed=42):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    random.seed(seed)

    # 1. 从 TSV 文件加载数据
    df = load_tsv_data(monomer_tsv_path, interface_tsv_path)
    if len(df) == 0:
        logging.error("No data loaded, exiting.")
        return
    logging.info(f"Total records: {len(df)}")

    # 2. Filter
    df = filter_data(df, cutoff_date)

    # 3. Cluster（build_cluster_groups 现在同时返回 cluster_to_root 映射）
    groups, cluster_to_root = build_cluster_groups(df)
    logging.info(f"Total connected groups: {len(groups)}")

    # 4. Select Validation Groups
    val_group_roots, cluster_to_root = select_validation_groups(groups, df, val_split_ratio)

    # 5. Split
    train_df, valid_df, dropped = split_dataframe(df, val_group_roots, cluster_to_root)

    logging.info(f"Split complete.")
    logging.info(f"Train records: {len(train_df)}")
    logging.info(f"Valid records: {len(valid_df)}")
    logging.info(f"Dropped records (low res in valid groups): {dropped}")

    # 5.5 在当前数据集上重新计算 weight
    logging.info("Recomputing weight for train set...")
    train_df = recompute_weight(train_df)
    logging.info("Recomputing weight for valid set...")
    valid_df = recompute_weight(valid_df)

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

    # 输出 chain 类型 CSV（不再传入 weight map）
    build_output_csv(train_chain_df, 'chain',
                     os.path.join(output_dir, 'train_chain.csv'))
    build_output_csv(valid_chain_df, 'chain',
                     os.path.join(output_dir, 'valid_chain.csv'))

    # 输出 interface 类型 CSV（不再传入 weight map）
    build_output_csv(train_interface_df, 'interface',
                     os.path.join(output_dir, 'train_interface.csv'))
    build_output_csv(valid_interface_df, 'interface',
                     os.path.join(output_dir, 'valid_interface.csv'))

    logging.info(f"Type-separated CSV files saved to {output_dir}")

    # 7. Extract related TSV files (monomer_chains and interface_residues)
    extract_related_tsv(train_df, valid_df, output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--monomer_tsv', type=str, required=True,
                        help='Full path to monomer_chains_fixed.tsv')
    parser.add_argument('--interface_tsv', type=str, required=True,
                        help='Full path to interface_residues_fixed.tsv')
    parser.add_argument('--output', type=str, default='/aceph/dataset/PDB_database/processed_pdb_5A', help='Output directory')
    parser.add_argument('--cutoff_date', type=str, default='2021-09-30', help='Cutoff date for training data')
    parser.add_argument('--val_split_ratio', type=float, default=0.00,
                        help='Ratio of groups to use for validation (default: 0.00)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    # initialization
    tfold_init(verb_levl='DEBUG')

    build_splits(
        monomer_tsv_path=args.monomer_tsv,
        interface_tsv_path=args.interface_tsv,
        output_dir=args.output,
        cutoff_date=args.cutoff_date,
        val_split_ratio=args.val_split_ratio,
        seed=args.seed
    )
