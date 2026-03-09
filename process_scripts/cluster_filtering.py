"""Cluster-level representative filtering for monomer and dimer (interface) data.

For each cluster, select the best representative based on:
  1. Resolution: lower is better; NMR/missing resolution ranked last
  2. Missing Residues: fewer is better
  3. Release Date: newer is better
  4. Experimental Method: X-ray > Cryo-EM > NMR > Other

Input:  indices.csv, interface_residues.tsv, monomer_chains.tsv from build_hdf5_files_ic.py
Output: filtered_indices.csv, filtered_interface_residues.tsv, filtered_monomer_chains.tsv
"""

import pandas as pd
import os
import logging
import argparse

from build_subsets import filter_data
from utils import tfold_init


# 实验方法优先级映射（数值越小优先级越高）
METHOD_PRIORITY = {
    'x-ray diffraction': 0,
    'x-ray': 0,
    'electron microscopy': 1,
    'cryo-em': 1,
    'electron crystallography': 1,
    'solution nmr': 2,
    'solid-state nmr': 2,
    'nmr': 2,
}
DEFAULT_METHOD_PRIORITY = 3  # 其他未知方法


def get_method_priority(method_str):
    """将实验方法字符串转换为优先级数值。

    Args:
        method_str: 实验方法字符串（可能含逗号分隔的多种方法）

    Returns:
        int: 优先级数值，越小优先级越高
    """
    if pd.isna(method_str) or not str(method_str).strip():
        return DEFAULT_METHOD_PRIORITY

    method_str = str(method_str).lower().strip()
    # 如果包含多种方法（逗号分隔），取优先级最高的
    methods = [m.strip() for m in method_str.split(',')]
    priorities = []
    for m in methods:
        matched = False
        for key, prio in METHOD_PRIORITY.items():
            if key in m:
                priorities.append(prio)
                matched = True
                break
        if not matched:
            priorities.append(DEFAULT_METHOD_PRIORITY)

    return min(priorities) if priorities else DEFAULT_METHOD_PRIORITY


def build_sort_key(df):
    """为 DataFrame 构建排序键列，用于簇内排序选取代表。

    排序逻辑（升序排列，第一行即为最优代表）：
      1. resolution_sort: 有效分辨率升序（无分辨率排最后）
      2. missing_residues: 缺失残基数升序
      3. date_sort: 发布日期降序（越新越好，取负数实现升序排列）
      4. method_priority: 实验方法优先级升序

    Args:
        df: 包含 resolution, missing_residues, release_date, structure_method 列的 DataFrame

    Returns:
        带有排序键列的 DataFrame（新增列会在后续删除）
    """
    df = df.copy()

    # 1. 分辨率排序键：无效分辨率（<=0 或 NaN）放最后
    df['resolution_num'] = pd.to_numeric(df['resolution'], errors='coerce')
    df['has_valid_resolution'] = (df['resolution_num'] > 0) & df['resolution_num'].notna()
    # 无有效分辨率的设为极大值
    df['resolution_sort'] = df['resolution_num'].where(df['has_valid_resolution'], 9999.0)

    # 2. 缺失残基数
    df['missing_residues_num'] = pd.to_numeric(df['missing_residues'], errors='coerce').fillna(9999)

    # 3. 发布日期排序键（越新越好 -> 降序 -> 用负的时间戳排升序）
    df['release_date_dt'] = pd.to_datetime(df['release_date'], errors='coerce')
    # 用时间戳的负数，日期越新值越小
    ref_date = pd.Timestamp('1970-01-01')
    df['date_sort'] = -(df['release_date_dt'] - ref_date).dt.total_seconds().fillna(0)

    # 4. 实验方法优先级
    df['method_priority'] = df['structure_method'].apply(get_method_priority)

    return df


def select_cluster_representative(group_df):
    """从一个 cluster 的所有记录中选取最优代表。

    Args:
        group_df: 同一 cluster 的所有记录 DataFrame

    Returns:
        代表记录（Series）
    """
    if len(group_df) == 1:
        return group_df.iloc[0]

    sorted_df = group_df.sort_values(
        by=['resolution_sort', 'missing_residues_num', 'date_sort', 'method_priority'],
        ascending=[True, True, True, True]
    )
    return sorted_df.iloc[0]


def filter_monomer_clusters(df):
    """Select best representative per cluster for monomer (chain) records.

    Group by cluster_id, pick one best record per group.

    Args:
        df: indices records (all types)

    Returns:
        De-duplicated DataFrame of type='chain' records
    """
    chain_df = df[df['type'] == 'chain'].copy()
    if len(chain_df) == 0:
        return chain_df

    chain_df = build_sort_key(chain_df)

    representatives = []
    for cluster_id, group in chain_df.groupby('cluster_id'):
        rep = select_cluster_representative(group)
        representatives.append(rep)

    result = pd.DataFrame(representatives)

    sort_cols = ['resolution_num', 'has_valid_resolution', 'resolution_sort',
                 'missing_residues_num', 'release_date_dt', 'date_sort', 'method_priority']
    result = result.drop(columns=[c for c in sort_cols if c in result.columns], errors='ignore')

    logging.info(f"Monomer dedup: {len(chain_df)} -> {len(result)} records")
    return result


def filter_interface_clusters(df):
    """Select best representative per cluster pair for interface records.

    Group by sorted (cluster_1_id, cluster_2_id) pair (so A:B == B:A),
    pick one best record per group.

    Args:
        df: indices records (all types)

    Returns:
        De-duplicated DataFrame of type='interface' records
    """
    intf_df = df[df['type'] == 'interface'].copy()
    if len(intf_df) == 0:
        return intf_df

    intf_df = build_sort_key(intf_df)

    def make_pair_key(row):
        c1 = str(row['cluster_1_id']) if pd.notna(row['cluster_1_id']) else ''
        c2 = str(row['cluster_2_id']) if pd.notna(row['cluster_2_id']) else ''
        return ':'.join(sorted([c1, c2]))

    intf_df['cluster_pair_key'] = intf_df.apply(make_pair_key, axis=1)

    representatives = []
    for pair_key, group in intf_df.groupby('cluster_pair_key'):
        rep = select_cluster_representative(group)
        representatives.append(rep)

    result = pd.DataFrame(representatives)

    sort_cols = ['resolution_num', 'has_valid_resolution', 'resolution_sort',
                 'missing_residues_num', 'release_date_dt', 'date_sort', 'method_priority',
                 'cluster_pair_key']
    result = result.drop(columns=[c for c in sort_cols if c in result.columns], errors='ignore')

    logging.info(f"Interface dedup: {len(intf_df)} -> {len(result)} records")
    return result


def filter_tsv_by_indices(filtered_df, input_tsv_path, output_tsv_path, record_type):
    """Filter TSV file based on de-duplicated indices, return matched keys.

    Args:
        filtered_df: de-duplicated indices DataFrame
        input_tsv_path: original TSV file path
        output_tsv_path: output TSV file path
        record_type: 'monomer' or 'interface'

    Returns:
        matched_keys: set of keys that were found in both indices and TSV
        total_index_keys: set of all keys from indices for this record type
        orphaned_in_indices: set of keys in indices but NOT in TSV
    """
    if not os.path.exists(input_tsv_path):
        logging.warning(f"TSV file not found: {input_tsv_path}")
        return set(), set(), set()

    tsv_df = pd.read_csv(input_tsv_path, sep='\t', dtype=str, keep_default_na=False, na_values=[''])
    logging.info(f"Original {record_type} TSV: {len(tsv_df)} rows")

    if record_type == 'monomer':
        type_df = filtered_df[filtered_df['type'] == 'chain']
        if len(type_df) == 0:
            logging.info(f"No monomer records after dedup, writing empty file")
            tsv_df.iloc[:0].to_csv(output_tsv_path, sep='\t', index=False)
            return set(), set(), set()
        index_keys = set(zip(type_df['pdb_id'].astype(str), type_df['chain_1_id'].astype(str)))
        tsv_keys = list(zip(tsv_df['pdb_id'], tsv_df['chain_1_id']))
        mask = [k in index_keys for k in tsv_keys]
    elif record_type == 'interface':
        type_df = filtered_df[filtered_df['type'] == 'interface']
        if len(type_df) == 0:
            logging.info(f"No interface records after dedup, writing empty file")
            tsv_df.iloc[:0].to_csv(output_tsv_path, sep='\t', index=False)
            return set(), set(), set()
        index_keys = set(zip(
            type_df['pdb_id'].astype(str),
            type_df['chain_1_id'].astype(str),
            type_df['chain_2_id'].astype(str)
        ))
        tsv_keys = list(zip(tsv_df['pdb_id'], tsv_df['chain_1_id'], tsv_df['chain_2_id']))
        mask = [k in index_keys for k in tsv_keys]
    else:
        logging.error(f"Unknown record_type: {record_type}")
        return set(), set(), set()

    filtered_tsv = tsv_df[mask]
    filtered_tsv.to_csv(output_tsv_path, sep='\t', index=False)

    # Compute matched keys (keys present in BOTH indices and TSV)
    tsv_key_set = set(tsv_keys)
    matched_keys = index_keys & tsv_key_set
    orphaned_in_indices = index_keys - tsv_key_set

    logging.info(f"Filtered {record_type} TSV: {len(filtered_tsv)} rows -> {output_tsv_path}")

    if orphaned_in_indices:
        logging.warning(
            f"{len(orphaned_in_indices)} {record_type} index records have NO matching TSV row "
            f"(orphaned). These will be removed from filtered_indices."
        )

    return matched_keys, index_keys, orphaned_in_indices


def remove_orphaned_indices(filtered_df, matched_interface_keys, matched_monomer_keys,
                            orphaned_interface_keys, output_dir):
    """Remove indices records that have no corresponding TSV row.

    This ensures 1:1 consistency between filtered_indices.csv and TSV files.
    Orphaned interface records are saved to missing_interface.csv for inspection.

    Args:
        filtered_df: de-duplicated indices DataFrame
        matched_interface_keys: set of (pdb_id, chain_1_id, chain_2_id) found in interface TSV
        matched_monomer_keys: set of (pdb_id, chain_1_id) found in monomer TSV
        orphaned_interface_keys: set of (pdb_id, chain_1_id, chain_2_id) in indices but NOT in TSV
        output_dir: output directory to save missing_interface.csv

    Returns:
        Cleaned DataFrame with orphaned records removed, count of removed records
    """
    keep_mask = []
    orphaned_rows = []
    removed_count = 0

    for _, row in filtered_df.iterrows():
        if row['type'] == 'interface':
            key = (str(row['pdb_id']), str(row['chain_1_id']), str(row['chain_2_id']))
            if key in matched_interface_keys:
                keep_mask.append(True)
            else:
                keep_mask.append(False)
                orphaned_rows.append(row)
                removed_count += 1
        elif row['type'] == 'chain':
            # Always keep chain records — monomer TSV only covers pure-monomer PDBs by design
            keep_mask.append(True)
        else:
            keep_mask.append(True)

    cleaned_df = filtered_df[keep_mask].reset_index(drop=True)

    # 将orphaned interface记录保存为missing_interface.csv
    if orphaned_rows:
        missing_df = pd.DataFrame(orphaned_rows)
        missing_csv_path = os.path.join(output_dir, 'missing_interface.csv')
        missing_df.to_csv(missing_csv_path, index=False)
        logging.info(
            f"Saved {len(missing_df)} orphaned interface records "
            f"(in indices but missing from TSV) to {missing_csv_path}"
        )
    else:
        logging.info("No orphaned interface records found. All indices have matching TSV rows.")

    return cleaned_df, removed_count


def run_cluster_filtering(indices_csv_path, output_dir, cutoff_date='2021-09-30'):
    """Main function: run cluster-level representative selection.

    Pipeline:
      1. Read indices.csv
      2. Basic filtering (date, validity)
      3. Cluster dedup for monomer and interface separately
      4. Filter corresponding TSV files
      5. Cross-validate indices vs TSV, remove orphaned interface records
      6. Output final filtered_indices.csv

    Args:
        indices_csv_path: path to indices.csv
        output_dir: output directory
        cutoff_date: cutoff date for filtering
    """
    logging.info(f"Reading {indices_csv_path}...")
    df = pd.read_csv(indices_csv_path, keep_default_na=False, na_values=[''])
    logging.info(f"Total records: {len(df)}")

    # Basic filtering (reuse logic from build_subsets)
    df = filter_data(df, cutoff_date)

    # Separate dedup for monomer and interface
    filtered_chains = filter_monomer_clusters(df)
    filtered_interfaces = filter_interface_clusters(df)

    # Merge results
    filtered_df = pd.concat([filtered_chains, filtered_interfaces], ignore_index=True)
    logging.info(
        f"Records after dedup: {len(filtered_df)} "
        f"(chain indices: {len(filtered_chains)}, interface indices: {len(filtered_interfaces)})"
    )

    os.makedirs(output_dir, exist_ok=True)

    # Filter corresponding TSV files and collect matched keys
    input_dir = os.path.dirname(indices_csv_path)

    monomer_tsv = os.path.join(input_dir, 'monomer_chains.tsv')
    filtered_monomer_tsv = os.path.join(output_dir, 'filtered_monomer_chains.tsv')
    matched_monomer_keys, all_monomer_keys, orphaned_monomer_keys = filter_tsv_by_indices(
        filtered_df, monomer_tsv, filtered_monomer_tsv, 'monomer'
    )

    interface_tsv = os.path.join(input_dir, 'interface_residues.tsv')
    filtered_interface_tsv = os.path.join(output_dir, 'filtered_interface_residues.tsv')
    matched_interface_keys, all_interface_keys, orphaned_interface_keys = filter_tsv_by_indices(
        filtered_df, interface_tsv, filtered_interface_tsv, 'interface'
    )

    # Cross-validate: remove interface index records with no TSV match
    filtered_df, removed_count = remove_orphaned_indices(
        filtered_df, matched_interface_keys, matched_monomer_keys,
        orphaned_interface_keys, output_dir
    )

    # Save final filtered indices
    filtered_csv_path = os.path.join(output_dir, 'filtered_indices.csv')
    filtered_df.to_csv(filtered_csv_path, index=False)
    logging.info(f"Saved filtered indices: {filtered_csv_path}")

    # Final counts
    final_chains = len(filtered_df[filtered_df['type'] == 'chain'])
    final_interfaces = len(filtered_df[filtered_df['type'] == 'interface'])

    # Statistics
    logging.info("=" * 60)
    logging.info("Cluster Representative Selection Summary:")
    logging.info(f"  Original records (after date/validity filter): {len(df)}")
    logging.info(f"  After cluster dedup:")
    logging.info(f"    - Chain index records (all PDBs): {len(filtered_chains)}")
    logging.info(f"    - Interface index records: {len(filtered_interfaces)}")
    logging.info(f"  After TSV cross-validation:")
    logging.info(f"    - Chain index records (final): {final_chains}")
    logging.info(f"    - Interface index records (final): {final_interfaces}")
    logging.info(f"    - Orphaned interface records removed: {removed_count}")
    logging.info(f"  Total filtered records: {len(filtered_df)}")
    logging.info(f"  Dedup ratio: {1 - len(filtered_df) / len(df):.2%}")
    logging.info("")
    logging.info("  NOTE: Chain index records cover ALL PDBs (with and without interfaces).")
    logging.info("  Monomer TSV only contains chains from PDBs with NO interfaces (by design).")
    logging.info(f"  -> Chain indices: {final_chains}, Monomer TSV matches: {len(matched_monomer_keys)}")
    logging.info(f"  -> Interface indices: {final_interfaces}, Interface TSV matches: {len(matched_interface_keys)}")
    logging.info("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Select best representative per cluster (dedup)')
    parser.add_argument('--input', type=str,
                        default='/aceph/dataset/PDB_database/processed_pdb_5A/indices.csv',
                        help='Path to indices.csv')
    parser.add_argument('--output', type=str,
                        default='/aceph/dataset/PDB_database/processed_pdb_5A',
                        help='Output directory')
    parser.add_argument('--cutoff_date', type=str, default='2021-09-30',
                        help='Cutoff date')
    args = parser.parse_args()

    tfold_init(verb_levl='DEBUG')

    run_cluster_filtering(
        indices_csv_path=args.input,
        output_dir=args.output,
        cutoff_date=args.cutoff_date,
    )
