"""Build HDF5 files for amino-acid sequences, atom coordinates, and validness masks."""

import os
import random
import logging
import json
import csv
import argparse
import multiprocessing
from multiprocessing import Pool, Manager, Process
from collections import Counter

import h5py
import torch
import numpy as np
from scipy.spatial import cKDTree

from utils import tfold_init
from utils import find_files_by_suffix
from utils import parse_fas_file_mult
from tools import mmCIFParser
from tools.prot_struct import ProtStruct

# Global variable to share data across processes (via copy-on-write on Linux)
GLOBAL_ID_MAPPING = {}
GLOBAL_CLUSTER_SIZES = {}            # {representative_id: number_of_members_in_cluster}

# Mapping from 3-letter to 1-letter amino acid codes
AA_3TO1 = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
}

# Mapping from 1-letter to 3-letter amino acid codes
AA_1TO3 = {v: k for k, v in AA_3TO1.items()}

def get_resolved_sequence(seq, cmsk):
    """从SEQRES序列中提取实际解析出3D坐标的残基序列。

    通过检查每个残基的CA原子是否有坐标来判断该残基是否被实际解析。
    Args:
        seq: SEQRES全长氨基酸序列（单字母）
        cmsk: 坐标mask矩阵，shape (L, M)，1表示原子有坐标
    Returns:
        resolved_seq: 仅包含有CA原子坐标的残基的序列字符串
        n_missing: 缺失残基数（SEQRES长度 - 实际解析残基数）
    """
    if isinstance(cmsk, torch.Tensor):
        cmsk = cmsk.numpy()
    resolved_chars = []
    for i, aa in enumerate(seq):
        # 检查该残基是否至少有一个原子有坐标（使用CA原子作为判断依据）
        # CA原子在atom14格式中索引为1（N=0, CA=1, C=2, O=3...）
        if cmsk[i, 1] == 1:  # CA原子有坐标
            resolved_chars.append(aa)
    resolved_seq = ''.join(resolved_chars)
    n_missing = len(seq) - len(resolved_chars)
    return resolved_seq, n_missing

def is_sequence_match(cif_seq, fasta_seq):
    """Check if CIF sequence matches FASTA sequence, allowing 'X' in CIF to match any char in FASTA."""
    if len(cif_seq) != len(fasta_seq):
        return False
    for c, f in zip(cif_seq, fasta_seq):
        if c != f and c != 'X':
            return False
    return True

def is_valid_assembly(details):
    """Check if the assembly details indicate a valid biological assembly."""
    if not details:
        return True
    d = str(details).lower()
    # Filter out if details explicitly say crystal structure/frame and not biological
    if ('crystal' in d or 'asymmetric' in d) and 'biological' not in d and 'assembly' not in d:
        return False
    return True

def get_interface_residues(prot_data, chain_id_1, chain_id_2, cutoff=8.0):
    """Extract residues participating in the interface between two chains.

    使用 cKDTree 进行批量空间距离查询，避免 Python 双重循环，
    时间复杂度从 O(L1*L2*M^2) 降低到 O((N1+N2)*log(N1+N2))。

    For each residue in chain_1, check if any of its atoms is within `cutoff`
    distance of any atom in chain_2, and vice versa.

    Returns:
        residues_1: list of (chain_id, residue_name_3letter, residue_index) for chain_1
        residues_2: list of (chain_id, residue_name_3letter, residue_index) for chain_2
    """
    data_1 = prot_data[chain_id_1]
    data_2 = prot_data[chain_id_2]

    seq_1 = data_1['seq']
    seq_2 = data_2['seq']
    coords_1 = data_1['cord']   # (L1, M, 3)
    coords_2 = data_2['cord']   # (L2, M, 3)
    mask_1 = data_1['cmsk']     # (L1, M)
    mask_2 = data_2['cmsk']     # (L2, M)

    # 转换为 numpy（如果是 tensor）
    if isinstance(coords_1, torch.Tensor):
        coords_1 = coords_1.numpy()
    if isinstance(coords_2, torch.Tensor):
        coords_2 = coords_2.numpy()
    if isinstance(mask_1, torch.Tensor):
        mask_1 = mask_1.numpy()
    if isinstance(mask_2, torch.Tensor):
        mask_2 = mask_2.numpy()

    L1 = len(seq_1)
    L2 = len(seq_2)

    # 提取链1所有有效原子坐标及其残基归属
    valid_idx_1 = np.where(mask_1 == 1)  # (res_indices, atom_indices)
    atoms_1 = coords_1[valid_idx_1]       # (N1, 3)
    res_ids_1 = valid_idx_1[0]            # 每个原子属于哪个残基

    # 提取链2所有有效原子坐标及其残基归属
    valid_idx_2 = np.where(mask_2 == 1)
    atoms_2 = coords_2[valid_idx_2]       # (N2, 3)
    res_ids_2 = valid_idx_2[0]

    residues_1 = []
    residues_2 = []

    if atoms_1.shape[0] == 0 or atoms_2.shape[0] == 0:
        return residues_1, residues_2

    # 构建 KD-Tree，用 query_ball_tree 批量查询距离内的原子对
    tree_1 = cKDTree(atoms_1)
    tree_2 = cKDTree(atoms_2)

    # 查询链1中每个原子在链2中 cutoff 范围内是否有邻居
    # 返回链1中与链2有接触的原子索引集合
    contact_pairs = tree_1.query_ball_tree(tree_2, r=cutoff)

    # 找出链1中有接触的残基
    interface_res_set_1 = set()
    interface_res_set_2 = set()

    for atom_idx_1, neighbors_in_2 in enumerate(contact_pairs):
        if len(neighbors_in_2) > 0:
            interface_res_set_1.add(res_ids_1[atom_idx_1])
            for atom_idx_2 in neighbors_in_2:
                interface_res_set_2.add(res_ids_2[atom_idx_2])

    # 按残基索引排序，构建返回结果
    for i in sorted(interface_res_set_1):
        aa_1letter = seq_1[i]
        aa_3letter = AA_1TO3.get(aa_1letter, 'UNK')
        residues_1.append((chain_id_1, aa_3letter, i + 1))  # 1-based residue index

    for j in sorted(interface_res_set_2):
        aa_1letter = seq_2[j]
        aa_3letter = AA_1TO3.get(aa_1letter, 'UNK')
        residues_2.append((chain_id_2, aa_3letter, j + 1))  # 1-based residue index

    return residues_1, residues_2

def get_interfaces_and_residues(prot_data, chain_ids, cutoff=5.0):
    """Detect interfaces and extract interface residues in a single pass.

    For each chain, extract all valid heavy-atom coordinates (hydrogen atoms
    are excluded by the atom14 representation) and build a cKDTree.  Then
    enumerate chain pairs using bounding-box pre-filtering and
    query_ball_tree to find atom pairs within *cutoff*.

    Args:
        prot_data: 蛋白质数据字典 {chain_id: {seq, cord, cmsk}}
        chain_ids: 待检测的链ID列表
        cutoff: 距离阈值（埃），同时用于接口检测和界面残基提取

    Returns:
        interfaces: 有接触的链对列表 [(cid1, cid2), ...]
        interface_residues: 界面残基字典 {(cid1, cid2): (residues_1, residues_2)}
            其中 residues_x 是 [(chain_id, aa_3letter, residue_index_1based), ...] 的列表
    """
    # 预提取所有链的有效原子坐标、残基归属和 KD-Tree
    chain_atoms = {}    # cid -> numpy array (N, 3)
    chain_res_ids = {}  # cid -> numpy array (N,)  每个原子所属残基索引
    chain_trees = {}    # cid -> cKDTree
    chain_bboxes = {}   # cid -> (min_coords, max_coords)

    for cid in chain_ids:
        cord = prot_data[cid]['cord']
        mask = prot_data[cid]['cmsk']

        if isinstance(cord, torch.Tensor):
            cord = cord.numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.numpy()

        valid_idx = np.where(mask == 1)
        atoms = cord[valid_idx]  # (N, 3)
        res_ids = valid_idx[0]   # 每个原子属于哪个残基

        if atoms.shape[0] > 0:
            chain_atoms[cid] = atoms
            chain_res_ids[cid] = res_ids
            chain_trees[cid] = cKDTree(atoms)
            chain_bboxes[cid] = (atoms.min(axis=0), atoms.max(axis=0))

    interfaces = []
    interface_residues = {}

    valid_chains = sorted([cid for cid in chain_ids if cid in chain_atoms])

    for i in range(len(valid_chains)):
        for j in range(i + 1, len(valid_chains)):
            cid1 = valid_chains[i]
            cid2 = valid_chains[j]

            # Bounding box 快速排除
            min1, max1 = chain_bboxes[cid1]
            min2, max2 = chain_bboxes[cid2]
            if np.any(min1 > max2 + cutoff) or np.any(min2 > max1 + cutoff):
                continue

            # 用 query_ball_tree 一次查询所有 cutoff 范围内的原子对
            contact_pairs = chain_trees[cid1].query_ball_tree(chain_trees[cid2], r=cutoff)

            # 从接触原子对中提取界面残基
            interface_res_set_1 = set()
            interface_res_set_2 = set()
            res_ids_1 = chain_res_ids[cid1]
            res_ids_2 = chain_res_ids[cid2]

            for atom_idx_1, neighbors_in_2 in enumerate(contact_pairs):
                if len(neighbors_in_2) > 0:
                    interface_res_set_1.add(res_ids_1[atom_idx_1])
                    for atom_idx_2 in neighbors_in_2:
                        interface_res_set_2.add(res_ids_2[atom_idx_2])

            # 如果没有接触，跳过
            if not interface_res_set_1:
                continue

            interfaces.append((cid1, cid2))

            # 构建残基结果列表
            seq_1 = prot_data[cid1]['seq']
            seq_2 = prot_data[cid2]['seq']

            residues_1 = []
            for idx in sorted(interface_res_set_1):
                aa_1letter = seq_1[idx]
                aa_3letter = AA_1TO3.get(aa_1letter, 'UNK')
                residues_1.append((cid1, aa_3letter, idx + 1))

            residues_2 = []
            for idx in sorted(interface_res_set_2):
                aa_1letter = seq_2[idx]
                aa_3letter = AA_1TO3.get(aa_1letter, 'UNK')
                residues_2.append((cid2, aa_3letter, idx + 1))

            interface_residues[(cid1, cid2)] = (residues_1, residues_2)

    return interfaces, interface_residues

def filter_chains(prot_data, chain_ids):
    """Filter chains based on distance to the central atom and token limit."""

    if len(chain_ids) <= 20:
        return chain_ids

    # Collect all valid CA atoms to find the center
    all_ca_coords = []
    chain_ca_coords = {}

    for chain_id in chain_ids:
        coords = prot_data[chain_id]['cord']   # shape: (L, M, 3)
        mask = prot_data[chain_id]['cmsk']     # shape: (L, M)
        seq = prot_data[chain_id]['seq']

        ca_coords = ProtStruct.get_atoms(seq, coords, ['CA'])    # shape: (L, 3)
        ca_mask = ProtStruct.get_atoms(seq, mask, ['CA'])        # shape: (L,)

        valid_ca = ca_coords[ca_mask == 1]
        if len(valid_ca) > 0:
            all_ca_coords.append(valid_ca)
            chain_ca_coords[chain_id] = valid_ca

    if not all_ca_coords:
        return chain_ids

    all_ca_coords_cat = torch.cat(all_ca_coords, dim=0)

    # Calculate global center
    global_center = torch.mean(all_ca_coords_cat, dim=0)

    # Find the central atom (closest to global center)
    dists_to_center = torch.norm(all_ca_coords_cat - global_center, dim=1)
    central_atom_idx = torch.argmin(dists_to_center)
    central_atom = all_ca_coords_cat[central_atom_idx]

    # Calculate distance of each chain to the central atom
    chain_dists = []
    for chain_id in chain_ids:
        if chain_id in chain_ca_coords:
            # Min distance from any CA in chain to central atom
            dists = torch.norm(chain_ca_coords[chain_id] - central_atom, dim=1)
            min_dist = torch.min(dists).item()
            chain_dists.append((chain_id, min_dist))
        else:
            # If no valid CA, put it at the end
            chain_dists.append((chain_id, float('inf')))

    # Sort by distance
    chain_dists.sort(key=lambda x: x[1])

    # Select top 20
    selected_chains = [x[0] for x in chain_dists[:20]]

    # Check token limit
    current_tokens = sum(len(prot_data[cid]['seq']) for cid in selected_chains)

    if current_tokens < 5120:
        for i in range(20, len(chain_dists)):
            chain_id = chain_dists[i][0]
            chain_len = len(prot_data[chain_id]['seq'])

            # Add chains until we reach or exceed 5120 tokens
            selected_chains.append(chain_id)
            current_tokens += chain_len

            if current_tokens >= 5120:
                break

    return selected_chains

def filter_ca_break_chains(prot_data, chain_ids, ca_dist_cutoff=10.0):
    """Filter out chains that have consecutive Cα atoms more than ca_dist_cutoff apart.

    Protein chains with any pair of consecutive resolved Cα atoms further than
    the cutoff are considered structurally unreliable and are removed.

    Args:
        prot_data: protein data dict {chain_id: {seq, cord, cmsk}}
        chain_ids: list of chain IDs to check
        ca_dist_cutoff: maximum allowed distance (Angstroms) between consecutive
                        Cα atoms (default: 10.0)

    Returns:
        filtered_chain_ids: list of chain IDs that passed the check
    """
    filtered = []
    for cid in chain_ids:
        seq = prot_data[cid]['seq']
        coords = prot_data[cid]['cord']   # (L, M, 3)
        mask = prot_data[cid]['cmsk']     # (L, M)

        if isinstance(coords, torch.Tensor):
            coords_np = coords.numpy()
        else:
            coords_np = coords
        if isinstance(mask, torch.Tensor):
            mask_np = mask.numpy()
        else:
            mask_np = mask

        # Extract CA coordinates; CA is always atom index 1 in atom14 format
        ca_coords = coords_np[:, 1, :]   # (L, 3)
        ca_mask = mask_np[:, 1]           # (L,)

        # Get indices of residues with valid CA atoms
        valid_indices = np.where(ca_mask == 1)[0]

        if len(valid_indices) < 2:
            # Cannot check continuity with fewer than 2 CA atoms; keep the chain
            filtered.append(cid)
            continue

        # Compute distances between consecutive valid CA atoms
        ca_valid = ca_coords[valid_indices]  # (N_valid, 3)
        diffs = ca_valid[1:] - ca_valid[:-1]  # (N_valid-1, 3)
        dists = np.sqrt(np.sum(diffs ** 2, axis=1))  # (N_valid-1,)

        # Only check truly consecutive residues (adjacent in sequence index)
        consecutive_mask = (valid_indices[1:] - valid_indices[:-1]) == 1
        if np.any(consecutive_mask):
            consecutive_dists = dists[consecutive_mask]
            if np.any(consecutive_dists > ca_dist_cutoff):
                max_dist = np.max(consecutive_dists)
                logging.debug('=== %s / filtered by CA break (max consecutive CA dist: %.2f A) ===',
                              cid, max_dist)
                continue

        filtered.append(cid)

    if len(filtered) < len(chain_ids):
        removed = set(chain_ids) - set(filtered)
        logging.info('Removed %d chain(s) with CA breaks (>%.1f A): %s',
                     len(removed), ca_dist_cutoff, sorted(removed))

    return filtered


def filter_clashing_chains(prot_data, chain_ids, clash_dist=1.7, clash_threshold=0.3):
    """Remove clashing chains iteratively.

    A clashing chain is one with >clash_threshold fraction of its atoms within
    clash_dist of an atom in another chain. When two chains clash with each
    other, the chain with the greater percentage of clashing atoms is removed.
    Ties are broken by (1) fewer total atoms removed first, then (2) larger
    chain ID removed first.

    The process is iterative: after removing a chain, clash fractions are
    recomputed among the remaining chains until no clashing pair exceeds the
    threshold.

    Args:
        prot_data: protein data dict {chain_id: {seq, cord, cmsk}}
        chain_ids: list of chain IDs to check
        clash_dist: distance threshold in Angstroms for clash detection (default: 1.7)
        clash_threshold: fraction of atoms that must be clashing to trigger
                         removal (default: 0.3, i.e. 30%)

    Returns:
        filtered_chain_ids: list of chain IDs after removing clashing chains
    """
    if len(chain_ids) <= 1:
        return chain_ids

    # Pre-extract all valid heavy-atom coordinates for each chain
    chain_atom_data = {}  # cid -> (atoms_array, n_total_atoms)
    for cid in chain_ids:
        cord = prot_data[cid]['cord']
        mask = prot_data[cid]['cmsk']
        if isinstance(cord, torch.Tensor):
            cord = cord.numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.numpy()
        valid_idx = np.where(mask == 1)
        atoms = cord[valid_idx]  # (N, 3)
        chain_atom_data[cid] = atoms

    remaining = list(chain_ids)
    removed_chains = []

    while True:
        # Build KD-trees for all remaining chains
        trees = {}
        for cid in remaining:
            atoms = chain_atom_data[cid]
            if atoms.shape[0] > 0:
                trees[cid] = cKDTree(atoms)

        # Compute clash fraction for each chain against all other remaining chains
        # clash_atoms[cid] = set of atom indices in cid that are within clash_dist
        #                     of any atom in any other chain
        clash_atoms = {cid: set() for cid in remaining}

        for i in range(len(remaining)):
            for j in range(i + 1, len(remaining)):
                cid_i = remaining[i]
                cid_j = remaining[j]
                if cid_i not in trees or cid_j not in trees:
                    continue

                # Query atoms in chain_i that are close to any atom in chain_j
                contact_pairs = trees[cid_i].query_ball_tree(trees[cid_j], r=clash_dist)
                for atom_idx_i, neighbors_in_j in enumerate(contact_pairs):
                    if len(neighbors_in_j) > 0:
                        clash_atoms[cid_i].add(atom_idx_i)
                        for atom_idx_j in neighbors_in_j:
                            clash_atoms[cid_j].add(atom_idx_j)

        # Compute clash fraction for each chain
        clash_fractions = {}
        for cid in remaining:
            n_total = chain_atom_data[cid].shape[0]
            if n_total == 0:
                clash_fractions[cid] = 0.0
            else:
                clash_fractions[cid] = len(clash_atoms[cid]) / n_total

        # Find chains exceeding the clash threshold
        clashing_chains = [cid for cid in remaining if clash_fractions[cid] > clash_threshold]

        if not clashing_chains:
            break  # No more clashing chains

        # Sort to determine which chain to remove:
        # 1) Higher clash fraction first (remove first)
        # 2) Fewer total atoms first (remove first)
        # 3) Larger chain ID first (remove first)
        clashing_chains.sort(key=lambda cid: (
            -clash_fractions[cid],            # higher fraction -> remove first
            chain_atom_data[cid].shape[0],    # fewer atoms -> remove first
            [-ord(c) for c in cid]            # larger chain ID -> remove first (lexicographic)
        ))

        # Remove the worst offender
        to_remove = clashing_chains[0]
        logging.info('Removing clashing chain %s (clash fraction: %.2f%%, total atoms: %d)',
                     to_remove, clash_fractions[to_remove] * 100, chain_atom_data[to_remove].shape[0])
        remaining.remove(to_remove)
        removed_chains.append(to_remove)

    if removed_chains:
        logging.info('Total %d clashing chain(s) removed: %s', len(removed_chains), removed_chains)

    return remaining


def build_hdf5_file(fas_dpath, cif_fpaths, hdf_fpath, csv_queue=None,
                    interface_tsv_queue=None, monomer_tsv_queue=None,
                    all_monomer_tsv_queue=None, interface_cutoff=5.0):
    """Build the HDF5 file."""

    # initialization
    n_atoms_warn = 20
    parser = mmCIFParser()
    logging.info('building the HDF5 file: %s', hdf_fpath)

    # build the HDF5 file
    pdb_ids = []  # list of PDB IDs appeared in the HDF5 file
    local_csv_data = []
    local_interface_tsv_data = []
    local_monomer_tsv_data = []
    local_all_monomer_tsv_data = []

    if GLOBAL_ID_MAPPING is None:
        logging.warning('GLOBAL_ID_MAPPING is None')
    else:
        logging.info('GLOBAL_ID_MAPPING is available')

    with h5py.File(hdf_fpath, 'w') as o_file:
        for cif_fpath in cif_fpaths:
            # parse FASTA & mmCIF files
            pdb_id = os.path.basename(cif_fpath).split('.')[0]
            fas_fpath = os.path.join(fas_dpath, f'{pdb_id}.fasta')
            if not os.path.exists(fas_fpath):
                logging.warning('no FASTA file found: %s', cif_fpath)
                continue
            aa_seq_dict = parse_fas_file_mult(fas_fpath)
            prot_data, meta_data, error_msg = parser.load(cif_fpath)
            if error_msg is not None:
                logging.warning('failed to parse the mmCIF file: %s (%s)', cif_fpath, error_msg)
                continue

            # Check assembly validity
            if not is_valid_assembly(meta_data.get('assembly_details', '')):
                logging.debug('=== %s / filtered by assembly details: %s ===', pdb_id,
                              meta_data.get('assembly_details', ''))
                continue

            # check whether each chain's amino-acid sequence matches the FASTA file
            chain_ids = []
            for chain_id, chain_data in prot_data.items():
                if chain_id not in aa_seq_dict:
                    logging.debug('=== %s / %s / filtered sequence ===', pdb_id, chain_id)
                    logging.debug(chain_data['seq'])
                elif not is_sequence_match(chain_data['seq'], aa_seq_dict[chain_id]):
                    logging.debug('=== %s / %s / mismatched sequences ===', pdb_id, chain_id)
                    logging.debug(chain_data['seq'])
                    logging.debug(aa_seq_dict[chain_id])
                elif torch.sum(chain_data['cmsk']) < n_atoms_warn:
                    logging.debug('=== %s / %s / too-few valid atoms ===', pdb_id, chain_id)
                    logging.debug('# of valid atoms: %d', torch.sum(chain_data['cmsk']))
                else:
                    # Check completeness (valid CA / sequence length)
                    ca_mask = ProtStruct.get_atoms(chain_data['seq'], chain_data['cmsk'], ['CA'])
                    valid_ca_count = torch.sum(ca_mask)
                    seq_len = len(chain_data['seq'])
                    completeness = valid_ca_count / seq_len if seq_len > 0 else 0.0

                    if completeness < 0.5:
                        logging.debug('=== %s / %s / low completeness (%.2f) ===', pdb_id, chain_id, completeness)
                        continue

                    # If matched with 'X', update the sequence to the one from FASTA
                    if chain_data['seq'] != aa_seq_dict[chain_id]:
                        chain_data['seq'] = aa_seq_dict[chain_id]
                    chain_ids.append(chain_id)
            if len(chain_ids) == 0:
                logging.warning('no valid chains found: %s', cif_fpath)
                continue

            # Filter chains based on distance to the central atom and token limit
            chain_ids = filter_chains(prot_data, chain_ids)

            # Filter out chains with consecutive CA atoms >10 Angstroms apart
            chain_ids = filter_ca_break_chains(prot_data, chain_ids, ca_dist_cutoff=10.0)
            if len(chain_ids) == 0:
                logging.warning('no valid chains after CA break filtering: %s', cif_fpath)
                continue

            # Remove clashing chains (>30% atoms within 1.7 Angstroms of another chain)
            chain_ids = filter_clashing_chains(prot_data, chain_ids, clash_dist=1.7, clash_threshold=0.3)
            if len(chain_ids) == 0:
                logging.warning('no valid chains after clash filtering: %s', cif_fpath)
                continue

            # save protein data into the HDF5 file
            group = o_file.create_group(pdb_id)
            group.create_dataset('reso', data=meta_data['resolution'])
            group.create_dataset('mthd', data=meta_data['structure_method'])
            group.create_dataset('date', data=meta_data['release_date'])

            # New fields from Protenix workflow
            if 'assembly_id' in meta_data:
                group.create_dataset('assembly_id', data=meta_data['assembly_id'])
            if 'assembly_details' in meta_data:
                group.create_dataset('assembly_details', data=meta_data['assembly_details'])
            if 'num_assembly_polymer_chains' in meta_data:
                group.create_dataset('num_assembly_polymer_chains', data=meta_data['num_assembly_polymer_chains'])

            if 'entity_poly_type' in meta_data:
                group.create_dataset('entity_poly_type', data=json.dumps(meta_data['entity_poly_type']))
            if 'sequences' in meta_data:
                group.create_dataset('sequences', data=json.dumps(meta_data['sequences']))

            # Collect chain info for CSV and TSV
            chain_info_dict = {}
            chain_csv_rows = []
            for chain_id in chain_ids:
                # chain_id is author chain id
                entity_id = meta_data.get('chain_to_entity', {}).get(chain_id, '')
                poly_type = meta_data.get('entity_poly_type', {}).get(entity_id, '')

                # Construct unique ID for mapping lookup
                mapping_key = f'{pdb_id}_{chain_id}'
                if GLOBAL_ID_MAPPING:
                    # Mapping file was loaded: skip chains not present in the mapping.
                    # A missing key means the sequence was either too short for MMseqs2
                    # or there is a key-format mismatch — either way the chain should
                    # not be assigned a fallback cluster_id that would break de-duplication.
                    cluster_id = GLOBAL_ID_MAPPING.get(mapping_key)
                    logging.debug('Mapping key: %s, Cluster ID: %s', mapping_key, cluster_id)
                    if cluster_id is None:
                        logging.warning(
                            '=== %s / %s / not found in cluster mapping, skipping chain ===',
                            pdb_id, chain_id
                        )
                        continue
                else:
                    # Mapping file was not loaded (file missing): fall back to mapping_key
                    # so that the pipeline can still produce output without a cluster file.
                    cluster_id = mapping_key

                # 计算缺失残基数
                chain_data = prot_data[chain_id]
                _, n_missing = get_resolved_sequence(chain_data['seq'], chain_data['cmsk'])

                chain_info_dict[chain_id] = {
                    'entity_id': entity_id,
                    'poly_type': poly_type,
                    'cluster_id': cluster_id,
                    'missing_residues': n_missing
                }

            # Update chain_ids to only include chains that have valid cluster mappings
            # This ensures consistency between chain_ids, chain_info_dict, HDF5, CSV, and TSV
            chain_ids = [cid for cid in chain_ids if cid in chain_info_dict]
            if len(chain_ids) == 0:
                logging.warning('no chains with valid cluster mapping found: %s', cif_fpath)
                # Remove the empty group from HDF5
                del o_file[pdb_id]
                continue

            # Record sequence lengths and num_prot_chains AFTER filtering
            seq_lens = [len(prot_data[cid]['seq']) for cid in chain_ids]
            group.create_dataset('seq_lens', data=np.array(seq_lens, dtype=np.int32))
            group.create_dataset('num_prot_chains', data=len(chain_ids))
            total_tokens = sum(seq_lens)

            # Build chain CSV rows AFTER total_tokens is computed
            for chain_id in chain_ids:
                info = chain_info_dict[chain_id]
                row = {
                    'type': 'chain',
                    'pdb_id': pdb_id,
                    'cluster_id': info['cluster_id'],
                    'assembly_id': meta_data.get('assembly_id', ''),
                    'release_date': meta_data.get('release_date', ''),
                    'resolution': meta_data.get('resolution', -1.0),
                    'structure_method': meta_data.get('structure_method', ''),
                    'missing_residues': info['missing_residues'],
                    'num_tokens': total_tokens,
                    'num_prot_chains': len(chain_ids),
                    'entity_1_id': info['entity_id'],
                    'chain_1_id': chain_id,
                    'sub_mol_1_type': info['poly_type'],
                    'cluster_1_id': info['cluster_id'],
                    'entity_2_id': '',
                    'chain_2_id': '',
                    'sub_mol_2_type': '',
                    'cluster_2_id': ''
                }
                chain_csv_rows.append(row)

            # Generate Interface data
            # Only calculate interfaces for selected chains
            subset_prot_data = {cid: prot_data[cid] for cid in chain_ids}
            interfaces, interface_residues_map = get_interfaces_and_residues(
                subset_prot_data, chain_ids, cutoff=interface_cutoff)

            # Collect interface CSV rows and TSV rows for this PDB
            interface_csv_rows = []
            interface_tsv_rows = []

            for cid1, cid2 in interfaces:
                info1 = chain_info_dict.get(cid1, {})
                info2 = chain_info_dict.get(cid2, {})

                cluster_1 = info1.get('cluster_id', '')
                cluster_2 = info2.get('cluster_id', '')

                # Cluster ID for interface is sorted and joined by :
                cluster_id = ":".join(sorted([cluster_1, cluster_2]))

                missing_1 = info1.get('missing_residues', 0)
                missing_2 = info2.get('missing_residues', 0)

                csv_row = {
                    'type': 'interface',
                    'pdb_id': pdb_id,
                    'cluster_id': cluster_id,
                    'assembly_id': meta_data.get('assembly_id', ''),
                    'release_date': meta_data.get('release_date', ''),
                    'resolution': meta_data.get('resolution', -1.0),
                    'structure_method': meta_data.get('structure_method', ''),
                    'missing_residues': missing_1 + missing_2,
                    'num_tokens': total_tokens,
                    'num_prot_chains': len(chain_ids),
                    'entity_1_id': info1.get('entity_id', ''),
                    'chain_1_id': cid1,
                    'sub_mol_1_type': info1.get('poly_type', ''),
                    'cluster_1_id': cluster_1,
                    'entity_2_id': info2.get('entity_id', ''),
                    'chain_2_id': cid2,
                    'sub_mol_2_type': info2.get('poly_type', ''),
                    'cluster_2_id': cluster_2
                }
                interface_csv_rows.append(csv_row)

                # Extract interface residues from pre-computed map
                residues_1, residues_2 = interface_residues_map[(cid1, cid2)]

                # Format residue lists as chain_id:residue_name:residue_id
                residues_1_str = ','.join(
                    [f'{r[0]}:{r[1]}:{r[2]}' for r in residues_1]
                ) if residues_1 else ''
                residues_2_str = ','.join(
                    [f'{r[0]}:{r[1]}:{r[2]}' for r in residues_2]
                ) if residues_2 else ''

                # Merge interface residues from both chains into a single field
                all_residues_parts = []
                if residues_1_str:
                    all_residues_parts.append(residues_1_str)
                if residues_2_str:
                    all_residues_parts.append(residues_2_str)
                merged_interface_residues = ','.join(all_residues_parts)

                # Chains column: comma-separated chain IDs involved in this interface
                chains_str = f'{cid1},{cid2}'

                # 获取两条链的实际解析序列（仅包含有3D坐标的残基），用","间隔
                resolved_seq_1, _ = get_resolved_sequence(prot_data[cid1]['seq'], prot_data[cid1]['cmsk'])
                resolved_seq_2, _ = get_resolved_sequence(prot_data[cid2]['seq'], prot_data[cid2]['cmsk'])
                interface_sequence = f'{resolved_seq_1},{resolved_seq_2}'

                tsv_row = {
                    'pdb_id': pdb_id,
                    'assembly_id': meta_data.get('assembly_id', ''),
                    'chains': chains_str,
                    'chain_1_id': cid1,
                    'chain_2_id': cid2,
                    'entity_1_id': info1.get('entity_id', ''),
                    'entity_2_id': info2.get('entity_id', ''),
                    'cluster_1_id': cluster_1,
                    'cluster_2_id': cluster_2,
                    'resolution': meta_data.get('resolution', -1.0),
                    'release_date': meta_data.get('release_date', ''),
                    'structure_method': meta_data.get('structure_method', ''),
                    'missing_residues_chain_1': missing_1,
                    'missing_residues_chain_2': missing_2,
                    'num_interface_residues_chain_1': len(residues_1),
                    'num_interface_residues_chain_2': len(residues_2),
                    'interface_residues_chain_1': residues_1_str,
                    'interface_residues_chain_2': residues_2_str,
                    'interface_residues': merged_interface_residues,
                    'sequence': interface_sequence,  # resolved residue sequence with 3D coordinates
                    'n_prot': 2,
                    'weight': 0.0  # placeholder; will be back-filled after all interfaces are collected
                }
                interface_tsv_rows.append(tsv_row)

            # Write CSV rows (both chain and interface types)
            for row in chain_csv_rows:
                if csv_queue is not None:
                    csv_queue.put(row)
                else:
                    local_csv_data.append(row)
            for row in interface_csv_rows:
                if csv_queue is not None:
                    csv_queue.put(row)
                else:
                    local_csv_data.append(row)

            # Determine whether this PDB has interfaces and dispatch to appropriate TSV
            has_interface = len(interfaces) > 0

            if has_interface:
                # Write interface TSV rows
                for row in interface_tsv_rows:
                    if interface_tsv_queue is not None:
                        interface_tsv_queue.put(row)
                    else:
                        local_interface_tsv_data.append(row)

            # Collect all chain IDs that participate in at least one interface
            interface_chain_ids = set()
            for cid1, cid2 in interfaces:
                interface_chain_ids.add(cid1)
                interface_chain_ids.add(cid2)

            # Write chain-level TSV rows:
            #   - monomer_tsv: only chains NOT in any interface
            #   - all_monomer_tsv: ALL valid chains
            for chain_id in chain_ids:
                info = chain_info_dict.get(chain_id, {})
                chain_cluster_id = info.get('cluster_id', '')
                n_clust = GLOBAL_CLUSTER_SIZES.get(chain_cluster_id, 1)
                monomer_row = {
                    'pdb_id': pdb_id,
                    'assembly_id': meta_data.get('assembly_id', ''),
                    'chains': chain_id,
                    'chain_1_id': chain_id,
                    'entity_1_id': info.get('entity_id', ''),
                    'cluster_1_id': chain_cluster_id,
                    'resolution': meta_data.get('resolution', -1.0),
                    'release_date': meta_data.get('release_date', ''),
                    'structure_method': meta_data.get('structure_method', ''),
                    'missing_residues': info.get('missing_residues', 0),
                    'num_tokens': len(prot_data[chain_id]['seq']),
                    'sequence': get_resolved_sequence(prot_data[chain_id]['seq'], prot_data[chain_id]['cmsk'])[0],
                    'n_prot': 1,
                    'weight': 0.0  # placeholder; will be back-filled after all monomers are collected
                }

                # ALL chains -> all_monomer_tsv
                if all_monomer_tsv_queue is not None:
                    all_monomer_tsv_queue.put(monomer_row)
                else:
                    local_all_monomer_tsv_data.append(monomer_row)

                # Only chains NOT participating in any interface -> monomer_tsv
                if chain_id not in interface_chain_ids:
                    if monomer_tsv_queue is not None:
                        monomer_tsv_queue.put(monomer_row)
                    else:
                        local_monomer_tsv_data.append(monomer_row)

            for chain_id in chain_ids:
                chain = group.create_group(chain_id)
                chain_data = prot_data[chain_id]
                chain.create_dataset('seq', data=chain_data['seq'])
                chain.create_dataset('cord', data=chain_data['cord'].numpy().astype(np.float32))
                chain.create_dataset('cmsk', data=chain_data['cmsk'].numpy().astype(np.int8))

            # record the current PDB ID
            pdb_ids.append(pdb_id)

    # record all the PDB IDs stored in the HDF5 file
    hdf_fname = os.path.basename(hdf_fpath)
    return hdf_fname, pdb_ids, local_csv_data, local_interface_tsv_data, local_monomer_tsv_data, local_all_monomer_tsv_data

def build_hdf5_file_wrapper(args):
    """Wrapper for build_hdf5_file to be used with pool.imap."""
    return build_hdf5_file(*args)

def csv_writer_listener(queue, csv_fpath, fieldnames):
    """Listener process to write CSV records from the queue."""
    with open(csv_fpath, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        csvfile.flush()
        while True:
            record = queue.get()
            if record is None:  # Kill signal
                break
            writer.writerow(record)
            csvfile.flush()

def tsv_writer_listener(queue, tsv_fpath, fieldnames):
    """Listener process to write TSV records from the queue."""
    with open(tsv_fpath, 'w', newline='') as tsvfile:
        writer = csv.DictWriter(tsvfile, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()
        tsvfile.flush()
        while True:
            record = queue.get()
            if record is None:  # Kill signal
                break
            writer.writerow(record)
            tsvfile.flush()

def compute_and_backfill_weights(interface_tsv_fpath, monomer_tsv_fpath, all_monomer_tsv_fpath):
    """Read TSV files, count cluster_id occurrences, compute weight, and rewrite files.

    For interface TSV:
        cluster_id = sorted(cluster_1_id, cluster_2_id) joined by ":"
        weight = n_prot / count(cluster_id)

    For monomer TSV (both monomer_chains.tsv and monomer_chains_all.tsv):
        cluster_id = cluster_1_id
        weight = n_prot / count(cluster_id)
    """

    # --- Interface TSV ---
    if os.path.exists(interface_tsv_fpath):
        logging.info("Back-filling weights for interface TSV: %s", interface_tsv_fpath)
        rows = []
        with open(interface_tsv_fpath, 'r', newline='') as f:
            reader = csv.DictReader(f, delimiter='\t')
            fieldnames = reader.fieldnames
            for row in reader:
                rows.append(row)

        # Count occurrences of each interface cluster_id
        cluster_ids = []
        for row in rows:
            cid = ":".join(sorted([row['cluster_1_id'], row['cluster_2_id']]))
            cluster_ids.append(cid)
        cluster_counts = Counter(cluster_ids)

        # Back-fill weight
        for row, cid in zip(rows, cluster_ids):
            n_prot = int(row.get('n_prot', 2))
            row['weight'] = n_prot / cluster_counts[cid]

        # Rewrite the file
        with open(interface_tsv_fpath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        logging.info("  Interface TSV: %d rows, %d unique cluster_ids",
                     len(rows), len(cluster_counts))

    # --- Monomer TSV files ---
    for tsv_fpath, label in [
        (monomer_tsv_fpath, "monomer"),
        (all_monomer_tsv_fpath, "all_monomer"),
    ]:
        if not os.path.exists(tsv_fpath):
            continue
        logging.info("Back-filling weights for %s TSV: %s", label, tsv_fpath)
        rows = []
        with open(tsv_fpath, 'r', newline='') as f:
            reader = csv.DictReader(f, delimiter='\t')
            fieldnames = reader.fieldnames
            for row in reader:
                rows.append(row)

        # Count occurrences of each chain cluster_id
        cluster_ids = [row['cluster_1_id'] for row in rows]
        cluster_counts = Counter(cluster_ids)

        # Back-fill weight
        for row in rows:
            n_prot = int(row.get('n_prot', 1))
            row['weight'] = n_prot / cluster_counts[row['cluster_1_id']]

        # Rewrite the file
        with open(tsv_fpath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        logging.info("  %s TSV: %d rows, %d unique cluster_ids",
                     label, len(rows), len(cluster_counts))


def main():
    """Main entry."""
    global GLOBAL_ID_MAPPING
    global GLOBAL_CLUSTER_SIZES
    global GLOBAL_INTERFACE_CLUSTER_SIZES

    # -------------------------------------------------------------------------
    # Argument parsing
    # -------------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description='Build HDF5 files for amino-acid sequences, atom coordinates, and validness masks.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # --- Path arguments ---
    parser.add_argument('--root_dir', type=str,
                        default='/aceph/dataset/PDB_database',
                        help='Root directory used to derive default sub-directory paths.')
    parser.add_argument('--cif_dir', type=str, default=None,
                        help='Directory containing mmCIF files. Default: <root_dir>/mmcif_files')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output root directory. Default: <root_dir>/processed_pdb_5A')
    parser.add_argument('--fas_dir', type=str, default=None,
                        help='Directory containing FASTA files. Default: <out_dir>/fasta.files.mult')
    parser.add_argument('--hdf_dir', type=str, default=None,
                        help='Directory for HDF5 output files. Default: <out_dir>/hdf5.files')
    parser.add_argument('--map_file', type=str, default=None,
                        help='Path to the HDF5-filename -> PDB-ID mapping file. Default: <out_dir>/h2p_mapping.txt')
    parser.add_argument('--csv_file', type=str, default=None,
                        help='Path to the output indices CSV file. Default: <out_dir>/indices.csv')
    parser.add_argument('--interface_tsv_file', type=str, default=None,
                        help='Path to the output interface residues TSV file. Default: <out_dir>/interface_residues.tsv')
    parser.add_argument('--monomer_tsv_file', type=str, default=None,
                        help='Path to the output monomer chains TSV file (chains not in any interface). '
                             'Default: <out_dir>/monomer_chains.tsv')
    parser.add_argument('--all_monomer_tsv_file', type=str, default=None,
                        help='Path to the output all monomer chains TSV file (all valid chains). '
                             'Default: <out_dir>/monomer_chains_all.tsv')
    parser.add_argument('--id_mapping_file', type=str, default=None,
                        help='Path to the sequence-cluster ID mapping file (MMSeqs2 format). '
                             'Default: <out_dir>/prot_clsts_mono_mmseqs2.txt')

    # --- Hyper-parameters ---
    parser.add_argument('--interface_cutoff', type=float, default=5.0,
                        help='Distance cutoff in Angstroms for interface detection.')
    parser.add_argument('--n_threads', type=int, default=376,
                        help='Number of parallel worker processes.')
    parser.add_argument('--n_prots_per_file', type=int, default=256,
                        help='Number of proteins stored per HDF5 file.')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed used to shuffle mmCIF file order.')
    parser.add_argument('--log_level', type=str, default='DEBUG',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging verbosity level.')

    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Derive paths: unspecified paths are inferred from root_dir / out_dir
    # -------------------------------------------------------------------------
    root_dir    = args.root_dir
    out_dpath   = args.out_dir           or os.path.join(root_dir, 'processed_pdb_5A')

    cif_dpath           = args.cif_dir           or os.path.join(root_dir, 'mmcif_files')
    fas_dpath           = args.fas_dir           or os.path.join(out_dpath, 'fasta.files.mult')
    hdf_dpath           = args.hdf_dir           or os.path.join(out_dpath, 'hdf5.files')
    map_fpath           = args.map_file          or os.path.join(out_dpath, 'h2p_mapping.txt')
    csv_fpath           = args.csv_file          or os.path.join(out_dpath, 'indices.csv')
    interface_tsv_fpath = args.interface_tsv_file or os.path.join(out_dpath, 'interface_residues.tsv')
    monomer_tsv_fpath   = args.monomer_tsv_file  or os.path.join(out_dpath, 'monomer_chains.tsv')
    all_monomer_tsv_fpath = args.all_monomer_tsv_file or \
        os.path.join(out_dpath, 'monomer_chains_all.tsv')
    id_mapping_fpath    = args.id_mapping_file   or os.path.join(out_dpath, 'id_mapping.txt')
    # id_mapping_fpath    = args.id_mapping_file   or os.path.join(out_dpath, 'prot_clsts_mono_mmseqs2.txt')

    interface_cutoff  = args.interface_cutoff
    n_threads         = args.n_threads
    n_prots_per_file  = args.n_prots_per_file

    # -------------------------------------------------------------------------
    # Initialization
    # -------------------------------------------------------------------------
    tfold_init(verb_levl=args.log_level)
    random.seed(args.seed)

    # Print runtime configuration
    logging.info("=" * 60)
    logging.info("Build HDF5 Files — Runtime Configuration")
    logging.info("  cif_dir             : %s", cif_dpath)
    logging.info("  out_dir             : %s", out_dpath)
    logging.info("  fas_dir             : %s", fas_dpath)
    logging.info("  hdf_dir             : %s", hdf_dpath)
    logging.info("  map_file            : %s", map_fpath)
    logging.info("  csv_file            : %s", csv_fpath)
    logging.info("  interface_tsv_file  : %s", interface_tsv_fpath)
    logging.info("  monomer_tsv_file    : %s", monomer_tsv_fpath)
    logging.info("  all_monomer_tsv_file: %s", all_monomer_tsv_fpath)
    logging.info("  id_mapping_file     : %s", id_mapping_fpath)
    logging.info("  interface_cutoff    : %.1f A", interface_cutoff)
    logging.info("  n_threads           : %d", n_threads)
    logging.info("  n_prots_per_file    : %d", n_prots_per_file)
    logging.info("  seed                : %d", args.seed)
    logging.info("=" * 60)

    # Load ID mapping
    if os.path.exists(id_mapping_fpath):
        logging.info(f"Loading ID mapping from {id_mapping_fpath}")
        cluster_members = {}  # {representative: [members]}
        with open(id_mapping_fpath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    representative = parts[0]   # First column is the cluster representative
                    cluster_members[representative] = parts  # All members including representative
                    for member in parts:        # All columns (including representative) map to it
                        GLOBAL_ID_MAPPING[member] = representative
        # Build chain-level cluster size mapping
        for representative, members in cluster_members.items():
            GLOBAL_CLUSTER_SIZES[representative] = len(members)

        logging.info(f"Loaded {len(GLOBAL_ID_MAPPING)} chain-to-cluster mappings, "
                     f"{len(GLOBAL_CLUSTER_SIZES)} chain clusters")
    else:
        logging.warning(f"ID mapping file not found at {id_mapping_fpath}")

    # find all the mmCIF files and split them into subsets
    cif_fpaths = find_files_by_suffix(cif_dpath, suffix='.cif')
    random.shuffle(cif_fpaths)
    n_prots = len(cif_fpaths)
    n_files = (n_prots + n_prots_per_file - 1) // n_prots_per_file

    # Setup Manager and Queues for CSV and TSV writing
    manager = Manager()
    csv_queue = manager.Queue()
    interface_tsv_queue = manager.Queue()
    monomer_tsv_queue = manager.Queue()
    all_monomer_tsv_queue = manager.Queue()

    # build HDF5 files
    args_list = []

    for idx_file in range(n_files):
        hdf_fname = f'rcsb-{idx_file:04d}-of-{n_files:04d}.hdf5'
        hdf_fpath = os.path.join(hdf_dpath, hdf_fname)
        idx_prot_beg = n_prots_per_file * idx_file
        idx_prot_end = min(n_prots, idx_prot_beg + n_prots_per_file)
        cif_fpaths_sel = cif_fpaths[idx_prot_beg:idx_prot_end]
        args_list.append((fas_dpath, cif_fpaths_sel, hdf_fpath, csv_queue,
                          interface_tsv_queue, monomer_tsv_queue,
                          all_monomer_tsv_queue, interface_cutoff))
    os.makedirs(hdf_dpath, exist_ok=True)

    # Prepare output files
    logging.info(f"Writing indices CSV to {csv_fpath}")
    csv_fieldnames = ['type', 'pdb_id', 'cluster_id', 'assembly_id', 'release_date', 'resolution',
                      'structure_method', 'missing_residues',
                      'num_tokens', 'num_prot_chains', 'entity_1_id', 'chain_1_id', 'sub_mol_1_type',
                      'cluster_1_id', 'entity_2_id', 'chain_2_id', 'sub_mol_2_type', 'cluster_2_id']

    interface_tsv_fieldnames = ['pdb_id', 'assembly_id', 'chains', 'chain_1_id', 'chain_2_id',
                                'entity_1_id', 'entity_2_id', 'cluster_1_id', 'cluster_2_id',
                                'resolution', 'release_date', 'structure_method',
                                'missing_residues_chain_1', 'missing_residues_chain_2',
                                'num_interface_residues_chain_1', 'num_interface_residues_chain_2',
                                'interface_residues_chain_1', 'interface_residues_chain_2',
                                'interface_residues', 'sequence', 'n_prot', 'weight']

    monomer_tsv_fieldnames = ['pdb_id', 'assembly_id', 'chains', 'chain_1_id',
                              'entity_1_id', 'cluster_1_id',
                              'resolution', 'release_date', 'structure_method',
                              'missing_residues', 'num_tokens', 'sequence', 'n_prot', 'weight']

    # Start the CSV writer process
    writer_process = Process(target=csv_writer_listener, args=(csv_queue, csv_fpath, csv_fieldnames))
    writer_process.start()

    # Start the interface TSV writer process
    logging.info(f"Writing interface residues TSV to {interface_tsv_fpath}")
    interface_tsv_process = Process(target=tsv_writer_listener,
                                    args=(interface_tsv_queue, interface_tsv_fpath, interface_tsv_fieldnames))
    interface_tsv_process.start()

    # Start the monomer TSV writer process
    logging.info(f"Writing monomer chains TSV to {monomer_tsv_fpath}")
    monomer_tsv_process = Process(target=tsv_writer_listener,
                                   args=(monomer_tsv_queue, monomer_tsv_fpath, monomer_tsv_fieldnames))
    monomer_tsv_process.start()

    # Start the all-monomer TSV writer process
    logging.info(f"Writing all monomer chains TSV to {all_monomer_tsv_fpath}")
    all_monomer_tsv_process = Process(
        target=tsv_writer_listener,
        args=(all_monomer_tsv_queue, all_monomer_tsv_fpath, monomer_tsv_fieldnames))
    all_monomer_tsv_process.start()

    with open(map_fpath, 'w', encoding='UTF-8') as map_file:

        with Pool(processes=n_threads) as pool:
            # Use imap_unordered to process results as they become available
            for hdf_fname, pdb_ids, _, _, _, _ in pool.imap_unordered(build_hdf5_file_wrapper, args_list):

                # Write mapping
                if pdb_ids:
                    logging.info('%s => %d', hdf_fname, len(pdb_ids))
                    map_file.write(' '.join([hdf_fname] + pdb_ids) + '\n')
                    map_file.flush()

                # CSV and TSV rows are handled by the listener processes via queues
                del pdb_ids

    # Signal all writer processes to finish
    csv_queue.put(None)
    writer_process.join()

    interface_tsv_queue.put(None)
    interface_tsv_process.join()

    monomer_tsv_queue.put(None)
    monomer_tsv_process.join()

    all_monomer_tsv_queue.put(None)
    all_monomer_tsv_process.join()

    # Back-fill weight column in all TSV files based on actual cluster_id counts
    compute_and_backfill_weights(interface_tsv_fpath, monomer_tsv_fpath, all_monomer_tsv_fpath)

    logging.info("Processing complete.")

if __name__ == '__main__':
    main()