"""Build HDF5 files for amino-acid sequences, atom coordinates, and validness masks."""

import os
import random
import logging
import json
import csv
import multiprocessing
from multiprocessing import Pool, Manager, Process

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


# Mapping from 3-letter to 1-letter amino acid codes
AA_3TO1 = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
}

# Mapping from 1-letter to 3-letter amino acid codes
AA_1TO3 = {v: k for k, v in AA_3TO1.items()}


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
    """一次性完成接口检测和界面残基提取，避免对同一链对重复计算。

    对每条链提取所有有效原子坐标并构建 cKDTree，然后遍历链对，
    用 query_ball_tree 在 cutoff 范围内同时判断是否接触并提取界面残基。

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


def build_hdf5_file(fas_dpath, cif_fpaths, hdf_fpath, csv_queue=None,
                    interface_tsv_queue=None, monomer_tsv_queue=None, interface_cutoff=5.0):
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

            group.create_dataset('num_prot_chains', data=len(chain_ids))

            # Record sequence lengths
            seq_lens = [len(prot_data[cid]['seq']) for cid in chain_ids]
            group.create_dataset('seq_lens', data=np.array(seq_lens, dtype=np.int32))

            total_tokens = sum(seq_lens)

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
                cluster_id = GLOBAL_ID_MAPPING.get(mapping_key, mapping_key)

                chain_info_dict[chain_id] = {
                    'entity_id': entity_id,
                    'poly_type': poly_type,
                    'cluster_id': cluster_id
                }

                row = {
                    'type': 'chain',
                    'pdb_id': pdb_id,
                    'cluster_id': cluster_id,
                    'assembly_id': meta_data.get('assembly_id', ''),
                    'release_date': meta_data.get('release_date', ''),
                    'resolution': meta_data.get('resolution', -1.0),
                    'num_tokens': total_tokens,
                    'num_prot_chains': len(chain_ids),
                    'entity_1_id': entity_id,
                    'chain_1_id': chain_id,
                    'sub_mol_1_type': poly_type,
                    'cluster_1_id': cluster_id,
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

                csv_row = {
                    'type': 'interface',
                    'pdb_id': pdb_id,
                    'cluster_id': cluster_id,
                    'assembly_id': meta_data.get('assembly_id', ''),
                    'release_date': meta_data.get('release_date', ''),
                    'resolution': meta_data.get('resolution', -1.0),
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
                    'num_interface_residues_chain_1': len(residues_1),
                    'num_interface_residues_chain_2': len(residues_2),
                    'interface_residues_chain_1': residues_1_str,
                    'interface_residues_chain_2': residues_2_str,
                    'interface_residues': merged_interface_residues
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
            else:
                # No interface: write each chain as a monomer row to monomer TSV
                for chain_id in chain_ids:
                    info = chain_info_dict.get(chain_id, {})
                    monomer_row = {
                        'pdb_id': pdb_id,
                        'assembly_id': meta_data.get('assembly_id', ''),
                        'chains': chain_id,
                        'chain_1_id': chain_id,
                        'entity_1_id': info.get('entity_id', ''),
                        'cluster_1_id': info.get('cluster_id', ''),
                        'resolution': meta_data.get('resolution', -1.0),
                        'release_date': meta_data.get('release_date', ''),
                        'num_tokens': len(prot_data[chain_id]['seq'])
                    }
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
    return hdf_fname, pdb_ids, local_csv_data, local_interface_tsv_data, local_monomer_tsv_data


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


def main():
    """Main entry."""
    global GLOBAL_ID_MAPPING

    # configurations
    root_dir = '/aceph/dataset/PDB_database'
    cif_dpath = os.path.join(root_dir, 'mmcif_files')
    out_dpath = os.path.join(root_dir, 'processed_pdb_5A')

    fas_dpath = os.path.join(out_dpath, 'fasta.files.mult')
    hdf_dpath = os.path.join(out_dpath, 'hdf5.files')
    map_fpath = os.path.join(out_dpath, 'h2p_mapping.txt')  # HDF5 file name => PDB IDs

    csv_fpath = os.path.join(out_dpath, 'indices.csv')
    interface_tsv_fpath = os.path.join(out_dpath, 'interface_residues.tsv')
    monomer_tsv_fpath = os.path.join(out_dpath, 'monomer_chains.tsv')
    # id_mapping_fpath = os.path.join(out_dpath, 'id_mapping.txt')
    id_mapping_fpath = os.path.join(out_dpath, 'prot_clsts_mono_mmseqs2.txt')  # Using MMSeqs2 clustering results (40%)
    interface_cutoff = 5.0

    n_threads = 376
    n_prots_per_file = 256

    # initialization
    tfold_init(verb_levl='DEBUG')
    random.seed(42)

    # Load ID mapping
    if os.path.exists(id_mapping_fpath):
        logging.info(f"Loading ID mapping from {id_mapping_fpath}")
        with open(id_mapping_fpath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    GLOBAL_ID_MAPPING[parts[0]] = parts[1]
    else:
        logging.warning(f"id_mapping.txt not found at {id_mapping_fpath}")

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

    # build HDF5 files
    args_list = []

    for idx_file in range(n_files):
        hdf_fname = f'rcsb-{idx_file:04d}-of-{n_files:04d}.hdf5'
        hdf_fpath = os.path.join(hdf_dpath, hdf_fname)
        idx_prot_beg = n_prots_per_file * idx_file
        idx_prot_end = min(n_prots, idx_prot_beg + n_prots_per_file)
        cif_fpaths_sel = cif_fpaths[idx_prot_beg:idx_prot_end]
        args_list.append((fas_dpath, cif_fpaths_sel, hdf_fpath, csv_queue,
                          interface_tsv_queue, monomer_tsv_queue, interface_cutoff))
    os.makedirs(hdf_dpath, exist_ok=True)

    # Prepare output files
    logging.info(f"Writing indices CSV to {csv_fpath}")
    csv_fieldnames = ['type', 'pdb_id', 'cluster_id', 'assembly_id', 'release_date', 'resolution',
                      'num_tokens', 'num_prot_chains', 'entity_1_id', 'chain_1_id', 'sub_mol_1_type',
                      'cluster_1_id', 'entity_2_id', 'chain_2_id', 'sub_mol_2_type', 'cluster_2_id']

    interface_tsv_fieldnames = ['pdb_id', 'assembly_id', 'chains', 'chain_1_id', 'chain_2_id',
                                'entity_1_id', 'entity_2_id', 'cluster_1_id', 'cluster_2_id',
                                'resolution', 'release_date',
                                'num_interface_residues_chain_1', 'num_interface_residues_chain_2',
                                'interface_residues_chain_1', 'interface_residues_chain_2',
                                'interface_residues']

    monomer_tsv_fieldnames = ['pdb_id', 'assembly_id', 'chains', 'chain_1_id',
                              'entity_1_id', 'cluster_1_id',
                              'resolution', 'release_date', 'num_tokens']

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

    with open(map_fpath, 'w', encoding='UTF-8') as map_file:

        with Pool(processes=n_threads) as pool:
            # Use imap_unordered to process results as they become available
            for hdf_fname, pdb_ids, _, _, _ in pool.imap_unordered(build_hdf5_file_wrapper, args_list):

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

    logging.info("Processing complete.")


if __name__ == '__main__':
    main()
