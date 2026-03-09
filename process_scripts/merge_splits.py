import os
import logging
import argparse

import pandas as pd

from utils import tfold_init


def _recompute_weight_for_merged(df, data_type):
    """为合并后的 DataFrame 重新计算 weight。

    - monomer_chains: cluster_id 
    - interface_residues: cluster_id 已保留（sorted 格式），直接使用

    weight = 1.0 / count(cluster_id)

    Args:
        df: 合并后的 DataFrame
        data_type: 'monomer_chains' 或 'interface_residues'

    Returns:
        重新计算 weight 后的 DataFrame
    """
    if len(df) == 0:
        return df

    df = df.copy()
    # interface 输出时保留了 cluster_id 列
    if 'cluster_id' not in df.columns:
        logging.warning("  Cannot rebuild cluster_id, skipping weight recomputation.")
        df['weight'] = 1.0
        return df

    # 统计 cluster_id 出现次数并计算 weight
    cid_counts = df['cluster_id'].value_counts()
    df['weight'] = df['cluster_id'].map(lambda cid: 1.0 / cid_counts[cid])

    logging.info(f"  Recomputed weight for {len(df)} rows, "
                 f"{len(cid_counts)} unique cluster_ids.")

    return df


def merge_split_tsvs(data_dir: str) -> None:
    """Merge train/valid TSV splits back into a single all_* file.

    Handles two file types:
      - monomer_chains      : train_monomer_chains.tsv  + valid_monomer_chains.tsv
      - interface_residues  : train_interface_residues.tsv + valid_interface_residues.tsv

    Output files are written to the same directory:
      - all_monomer_chains.tsv
      - all_interface_residues.tsv
    """
    types = [
        "monomer_chains",
        "interface_residues",
    ]

    for t in types:
        train_path = os.path.join(data_dir, f"train_{t}.tsv")
        valid_path = os.path.join(data_dir, f"valid_{t}.tsv")
        out_path   = os.path.join(data_dir, f"merged_{t}.tsv")

        # Validate input files
        missing = [p for p in (train_path, valid_path) if not os.path.exists(p)]
        if missing:
            logging.warning(f"Skipping '{t}': file(s) not found: {missing}")
            continue

        logging.info(f"Reading {train_path}...")
        train_df = pd.read_csv(train_path, sep="\t", dtype=str)
        logging.info(f"  train_{t}.tsv: {len(train_df)} rows")

        logging.info(f"Reading {valid_path}...")
        valid_df = pd.read_csv(valid_path, sep="\t", dtype=str)
        logging.info(f"  valid_{t}.tsv: {len(valid_df)} rows")

        all_df = pd.concat([train_df, valid_df], ignore_index=True)
        logging.info(f"  Merged total: {len(all_df)} rows")

        # 重新计算 weight（合并后数据量变化，需要更新）
        logging.info(f"  Recomputing weight for merged {t}...")
        all_df = _recompute_weight_for_merged(all_df, t)

        all_df.to_csv(out_path, sep="\t", index=False)
        logging.info(f"  Saved -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge train/valid TSV splits into all_*.tsv files."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/pdb_data/processed_pdb_260303",
        help="Directory containing train_*.tsv and valid_*.tsv files.",
    )
    args = parser.parse_args()

    tfold_init(verb_levl="INFO")

    merge_split_tsvs(data_dir=args.data_dir)
