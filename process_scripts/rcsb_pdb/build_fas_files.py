"""Build FASTA files for monomer & multimer sequences.

Notes:
* Per-chain sequences are filtered based on following criteria:
  > Each chain is not shorter than 4 residues.
  > There is no non-standard AA types.
  > There is no AA type accounts for more than 50% of amino-aicd sequence.
"""

import os
import gzip
import logging
import argparse
from collections import defaultdict
from collections import OrderedDict

import numpy as np
from tqdm import tqdm

from tfold.utils import tfold_init
from tfold.utils import export_fas_file
from tfold.utils import export_fas_file_mult
from tfold.tools.prot_constants import RESD_NAMES_1C


def parse_gzp_file(path):
    """Parse the GZIP-compressed plain-text file of amino-acid sequences."""

    aa_seq_dict = defaultdict(dict)
    pdb_id = None

    # Use text mode to read line by line to save memory
    with gzip.open(path, 'rt', encoding='utf-8') as i_file:
        for i_line in i_file:
            if i_line.startswith('>'):
                sub_strs = i_line[1:].split()
                try:
                    pdb_id, chain_id = sub_strs[0].split('_')
                except ValueError:
                    pdb_id = None
                    continue

                # Check protein type
                # Expected format: >1A00_A mol:protein length:100 ...
                if len(sub_strs) > 1 and sub_strs[1].startswith('mol:'):
                    prot_type = sub_strs[1][4:]  # skip the 'mol:' prefix
                    if prot_type == 'protein':
                        aa_seq_dict[pdb_id][chain_id] = ''
                    else:
                        pdb_id = None  # indicating that the current entry should be skipped
                else:
                    pdb_id = None
            elif pdb_id is not None:
                aa_seq_dict[pdb_id][chain_id] += i_line.strip()

    return aa_seq_dict


def filter_data(aa_seq_dict_src):
    """Filter the sequence data by various criteria."""

    # configurations
    n_resds_min = 4
    ratio_max = 0.5

    # Pre-compute residue mapping for speed
    resd_map = {aa: i for i, aa in enumerate(RESD_NAMES_1C)}
    valid_resds = set(RESD_NAMES_1C)

    # filter the sequence data by various criteria
    aa_seq_dict_dst = {}
    for pdb_id in tqdm(aa_seq_dict_src, desc='filtering the sequence data'):
        aa_seq_dict_dst_sel = {}
        for chain_id, aa_seq in aa_seq_dict_src[pdb_id].items():
            if len(aa_seq) < n_resds_min:
                continue

            # Check for non-standard AA
            if not set(aa_seq).issubset(valid_resds):
                continue

            # Optimized index lookup
            ridx_vec = np.array([resd_map[x] for x in aa_seq])
            bcnt_vec = np.bincount(ridx_vec, minlength=len(RESD_NAMES_1C))

            if np.max(bcnt_vec) / len(aa_seq) > ratio_max:
                continue
            aa_seq_dict_dst_sel[chain_id] = aa_seq
        if len(aa_seq_dict_dst_sel) != 0:
            aa_seq_dict_dst[pdb_id] = aa_seq_dict_dst_sel

    return aa_seq_dict_dst


def build_fas_files(aa_seq_dict, out_dpath):
    """Build FASTA files for monomer & multimer sequences."""

    # setup file & directory paths
    map_fpath = os.path.join(out_dpath, 'id_mapping.txt')  # (source ID, re-mapped ID)
    fas_dpath_mono = os.path.join(out_dpath, 'fasta.files.mono')
    fas_dpath_mult = os.path.join(out_dpath, 'fasta.files.mult')
    pid_fpath_mono = os.path.join(out_dpath, 'prot_ids_mono.txt')
    pid_fpath_mult = os.path.join(out_dpath, 'prot_ids_mult.txt')

    # initialization
    os.makedirs(out_dpath, exist_ok=True)
    os.makedirs(fas_dpath_mono, exist_ok=True)
    os.makedirs(fas_dpath_mult, exist_ok=True)

    # build the inverted mapping from sequence to protein IDs
    aa_seq_dict_inv = defaultdict(list)  # key: aa_seq / val: list of protein IDs
    for pdb_id in aa_seq_dict:
        for chain_id, aa_seq in aa_seq_dict[pdb_id].items():
            prot_id = f'{pdb_id}_{chain_id}'
            aa_seq_dict_inv[aa_seq].append(prot_id)
    for aa_seq in aa_seq_dict_inv:
        aa_seq_dict_inv[aa_seq].sort()  # sort by alphabetical ordering of protein IDs

    # export the ID mapping to a plain-text file
    map_list = []
    for prot_ids in aa_seq_dict_inv.values():
        for prot_id in prot_ids:
            map_list.append((prot_id, prot_ids[0]))
    map_list.sort(key=lambda x: x[0])
    with open(map_fpath, 'w', encoding='UTF-8') as o_file:
        for prot_id_src, prot_id_map in map_list:
            o_file.write(f'{prot_id_src} {prot_id_map}\n')

    # build FASTA files for monomer sequences
    prot_ids_mono = []
    for aa_seq, prot_ids in aa_seq_dict_inv.items():
        prot_id = prot_ids[0]  # only build a FASTA file for the first protein ID
        prot_ids_mono.append(prot_id)
        fas_fpath = os.path.join(fas_dpath_mono, f'{prot_id}.fasta')
        export_fas_file(prot_id, aa_seq, fas_fpath)
    prot_ids_mono.sort()
    with open(pid_fpath_mono, 'w', encoding='UTF-8') as o_file:
        o_file.write('\n'.join(prot_ids_mono) + '\n')

    # build FASTA files for multimer sequences
    for pdb_id in aa_seq_dict:
        chain_ids = sorted(list(aa_seq_dict[pdb_id].keys()))
        aa_seq_dict_out = OrderedDict({x: aa_seq_dict[pdb_id][x] for x in chain_ids})
        fas_fpath = os.path.join(fas_dpath_mult, f'{pdb_id}.fasta')
        export_fas_file_mult(aa_seq_dict_out, fas_fpath)
    prot_ids_mult = sorted(list(aa_seq_dict.keys()))
    with open(pid_fpath_mult, 'w', encoding='UTF-8') as o_file:
        o_file.write('\n'.join(prot_ids_mult) + '\n')


def main():
    """Main entry."""

    parser = argparse.ArgumentParser(description="Build FASTA files from PDB seqres.")
    parser.add_argument('--root_dir', type=str, default='/data/PDB_database',
                        help='Root directory containing raw.data/pdb_seqres.txt.gz')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory. If None, defaults to root_dir/tFold')

    args = parser.parse_args()

    # configurations
    root_dir = args.root_dir
    gzp_fpath = os.path.join(root_dir, 'raw.data/pdb_seqres_2024_12_26.txt.gz')

    if args.out_dir:
        out_dpath = args.out_dir
    else:
        out_dpath = os.path.join(root_dir, 'tFold')

    # initialization
    tfold_init()

    # parse the GZIP-compressed plain-text file
    logging.info(f'Parsing {gzp_fpath}...')
    aa_seq_dict = parse_gzp_file(gzp_fpath)
    logging.info('# of PDB IDs (pre-filtering): %d', len(aa_seq_dict))
    logging.info('# of sequences (pre-filtering): %d', sum([len(x) for x in aa_seq_dict.values()]))

    # filter the sequence data
    aa_seq_dict = filter_data(aa_seq_dict)
    logging.info('# of PDB IDs (post-filtering): %d', len(aa_seq_dict))
    logging.info('# of sequences (post-filtering): %d', sum([len(x) for x in aa_seq_dict.values()]))

    # build FASTA files for monomer & multimer sequences
    logging.info(f'Building FASTA files in {out_dpath}...')
    build_fas_files(aa_seq_dict, out_dpath)


if __name__ == '__main__':
    main()
