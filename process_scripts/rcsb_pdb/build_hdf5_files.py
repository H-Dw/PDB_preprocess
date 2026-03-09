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

from tfold.utils import tfold_init
from tfold.utils import find_files_by_suffix
from tfold.utils import parse_fas_file_mult
from tfold.tools import mmCIFParser
from tfold.tools.prot_struct import ProtStruct


# Global variable to share data across processes (via copy-on-write on Linux)
GLOBAL_ID_MAPPING = {}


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


def build_hdf5_file(fas_dpath, cif_fpaths, hdf_fpath, csv_queue=None):
    """Build the HDF5 file."""

    # initialization
    n_atoms_warn = 20
    parser = mmCIFParser()
    logging.info('building the HDF5 file: %s', hdf_fpath)

    # build the HDF5 file
    pdb_ids = []  # list of PDB IDs appeared in the HDF5 file
    local_csv_data = []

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

            # Collect CSV data
            chain_info_dict = {}
            for chain_id in chain_ids:
                # chain_id is author chain id
                entity_id = meta_data.get('chain_to_entity', {}).get(chain_id, '')
                poly_type = meta_data.get('entity_poly_type', {}).get(entity_id, '')

                # Construct unique ID for mapping lookup
                # Assuming mapping key is PDBID_ChainID
                mapping_key = f'{pdb_id}_{chain_id}'
                cluster_id = GLOBAL_ID_MAPPING.get(mapping_key, mapping_key)  # Default to key if not found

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
                if csv_queue is not None:
                    csv_queue.put(row)
                else:
                    local_csv_data.append(row)

            # Generate Interface CSV data
            # Optimization: Only calculate interfaces for selected chains
            subset_prot_data = {cid: prot_data[cid] for cid in chain_ids}
            interfaces = mmCIFParser.get_interfaces(subset_prot_data, cutoff=8.0)
            for cid1, cid2 in interfaces:
                info1 = chain_info_dict.get(cid1, {})
                info2 = chain_info_dict.get(cid2, {})

                cluster_1 = info1.get('cluster_id', '')
                cluster_2 = info2.get('cluster_id', '')

                # Cluster ID for interface is sorted and joined by :
                cluster_id = ":".join(sorted([cluster_1, cluster_2]))

                row = {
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
                if csv_queue is not None:
                    csv_queue.put(row)
                else:
                    local_csv_data.append(row)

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
    return hdf_fname, pdb_ids, local_csv_data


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


def main():
    """Main entry."""
    global GLOBAL_ID_MAPPING

    # configurations
    root_dir = '/data/PDB_database'
    cif_dpath = os.path.join(root_dir, 'mmcif_files')
    out_dpath = os.path.join(root_dir, 'tFold')

    fas_dpath = os.path.join(out_dpath, 'fasta.files.mult')
    hdf_dpath = os.path.join(out_dpath, 'hdf5.files')
    map_fpath = os.path.join(out_dpath, 'h2p_mapping.txt')  # HDF5 file name => PDB IDs
    csv_fpath = os.path.join(out_dpath, 'indices.csv')
    id_mapping_fpath = os.path.join(out_dpath, 'id_mapping.txt')

    n_threads = 10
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

    # Setup Manager and Queue for CSV writing
    manager = Manager()
    csv_queue = manager.Queue()

    # build HDF5 files
    args_list = []

    for idx_file in range(n_files):
        hdf_fname = f'rcsb-{idx_file:04d}-of-{n_files:04d}.hdf5'
        hdf_fpath = os.path.join(hdf_dpath, hdf_fname)
        idx_prot_beg = n_prots_per_file * idx_file
        idx_prot_end = min(n_prots, idx_prot_beg + n_prots_per_file)
        cif_fpaths_sel = cif_fpaths[idx_prot_beg:idx_prot_end]
        args_list.append((fas_dpath, cif_fpaths_sel, hdf_fpath, csv_queue))
    os.makedirs(hdf_dpath, exist_ok=True)

    # Prepare output files
    logging.info(f"Writing indices CSV to {csv_fpath}")
    fieldnames = ['type', 'pdb_id', 'cluster_id', 'assembly_id', 'release_date', 'resolution',
                  'num_tokens', 'num_prot_chains', 'entity_1_id', 'chain_1_id', 'sub_mol_1_type',
                  'cluster_1_id', 'entity_2_id', 'chain_2_id', 'sub_mol_2_type', 'cluster_2_id']

    # Start the CSV writer process
    writer_process = Process(target=csv_writer_listener, args=(csv_queue, csv_fpath, fieldnames))
    writer_process.start()

    with open(map_fpath, 'w', encoding='UTF-8') as map_file:

        with Pool(processes=n_threads) as pool:
            # Use imap_unordered to process results as they become available
            # This prevents accumulating all results in memory
            for hdf_fname, pdb_ids, _ in pool.imap_unordered(build_hdf5_file_wrapper, args_list):

                # Write mapping
                if pdb_ids:
                    logging.info('%s => %d', hdf_fname, len(pdb_ids))
                    map_file.write(' '.join([hdf_fname] + pdb_ids) + '\n')
                    map_file.flush()

                # CSV rows are handled by the listener process via queue
                # Explicitly delete to free memory (though Python GC should handle it)
                del pdb_ids

    # Signal the writer process to finish
    csv_queue.put(None)
    writer_process.join()

    logging.info("Processing complete.")


if __name__ == '__main__':
    main()
