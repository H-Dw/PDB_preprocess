"""Build sequence clusters w/ CD-HIT or MMseqs2."""

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

from tfold.utils import get_tmp_dpath


def build_seq_clsts_cdhit(fas_fpath_aio, tmp_dpath):
    """Build sequence clusters w/ CD-HIT."""

    # setup file paths
    fas_fpath_cls = os.path.join(tmp_dpath, 'clusters.fasta')
    cls_fpath = f'{fas_fpath_cls}.clstr'

    # run CD-HIT
    cmd = f'cd-hit -i {fas_fpath_aio} -o {fas_fpath_cls} -c 0.4 -n 2 -T 0'
    print(f"Executing: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

    # obtain sequence clusters
    regex_hdr = re.compile(r'^>Cluster [0-9]+$')
    regex_pid = re.compile(r'>[0-9a-z]{4}_[0-9A-Za-z]+...')
    clst_infos = []
    
    if not os.path.exists(cls_fpath):
        raise FileNotFoundError(f"CD-HIT output file not found: {cls_fpath}")

    with open(cls_fpath, 'r', encoding='UTF-8') as i_file:
        for i_line in i_file:
            i_line = i_line.strip()
            if not i_line:
                continue
                
            if regex_hdr.match(i_line):
                clst_infos.append([])  # append an empty cluster
            else:
                sub_strs = i_line.split()
                # Expected format: 0	200aa, >1a2b_A... *
                if len(sub_strs) < 3:
                    continue
                    
                if not regex_pid.search(sub_strs[2]):
                    print(f"Warning: invalid sub-string format in CD-HIT output: {sub_strs[2]}")
                    continue
                    
                prot_id = sub_strs[2][1:-3]  # extract the protein ID
                clst_infos[-1].append(prot_id)

    # sort clusters in the descending order of cluster size
    clst_infos.sort(key=lambda x: len(x), reverse=True)

    return clst_infos


def build_seq_clsts_mmseqs2(fas_fpath_aio, tmp_dpath):
    """Build sequence clusters w/ MMseqs2."""

    # setup file paths
    out_prfx = os.path.join(tmp_dpath, 'clusterRes')
    tmp_prfx = os.path.join(tmp_dpath, 'mmseqs2_tmp')
    tsv_fpath = f'{out_prfx}_cluster.tsv'
    
    if not os.path.exists(tmp_prfx):
        os.makedirs(tmp_prfx, exist_ok=True)

    # run MMseqs2
    cmd = f'mmseqs easy-cluster {fas_fpath_aio} {out_prfx} {tmp_prfx} --min-seq-id 0.4 -c 0.8 --cov-mode 1'
    print(f"Executing: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

    # obtain sequence clusters
    clst_dict = defaultdict(list)
    
    if not os.path.exists(tsv_fpath):
        raise FileNotFoundError(f"MMseqs2 output file not found: {tsv_fpath}")

    with open(tsv_fpath, 'r', encoding='UTF-8') as i_file:
        for i_line in i_file:
            parts = i_line.split()
            if len(parts) >= 2:
                prot_id_pri, prot_id_sec = parts[0], parts[1]
                clst_dict[prot_id_pri].append(prot_id_sec)
                
    clst_infos = list(clst_dict.values())

    # sort clusters in the descending order of cluster size
    clst_infos.sort(key=lambda x: len(x), reverse=True)

    return clst_infos


def main():
    """Main entry."""
    parser = argparse.ArgumentParser(description='Build sequence clusters w/ CD-HIT or MMseqs2.')
    parser.add_argument('--root_dir', type=str, default='/data/PDB_database/tFold',
                        help='Root directory containing fasta.files.mono and prot_ids_mono.txt')
    parser.add_argument('--method', type=str, choices=['cdhit', 'mmseqs2'], default='mmseqs2',
                        help='Clustering method (default: mmseqs2)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory to save the output file (default: root_dir)')
    
    args = parser.parse_args()

    # configurations
    root_dir = args.root_dir
    fas_dpath = os.path.join(root_dir, 'fasta.files.mono')
    pid_fpath = os.path.join(root_dir, 'prot_ids_mono.txt')
    
    if not os.path.exists(root_dir):
        print(f"Error: Root directory '{root_dir}' does not exist.")
        sys.exit(1)

    tmp_dpath = get_tmp_dpath()
    try:
        fas_fpath_aio = os.path.join(tmp_dpath, 'all_in_one.fasta')
        method = args.method
        output_dir = args.output_dir if args.output_dir else root_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            
        pcl_fpath = os.path.join(output_dir, f'prot_clsts_mono_{method}.txt')

        print("Building all-in-one FASTA file...")
        # build a FASTA file containing all the amino-acid sequences
        if not os.path.exists(pid_fpath):
             print(f"Error: {pid_fpath} not found.")
             sys.exit(1)
             
        with open(pid_fpath, 'r', encoding='UTF-8') as i_file:
            prot_ids = [i_line.strip() for i_line in i_file if i_line.strip()]
            
        with open(fas_fpath_aio, 'w', encoding='UTF-8') as o_file:
            for prot_id in prot_ids:
                fas_fpath_src = os.path.join(fas_dpath, f'{prot_id}.fasta')
                if os.path.exists(fas_fpath_src):
                    with open(fas_fpath_src, 'r', encoding='UTF-8') as i_file:
                        o_file.write(i_file.read())
                else:
                    print(f"Warning: {fas_fpath_src} not found.")

        # build sequence clusters
        print(f"Clustering sequences using {method}...")
        if method == 'cdhit':
            clst_infos = build_seq_clsts_cdhit(fas_fpath_aio, tmp_dpath)
        elif method == 'mmseqs2':
            clst_infos = build_seq_clsts_mmseqs2(fas_fpath_aio, tmp_dpath)
        else:
            raise ValueError(f'unrecognized sequence clustering method: {method}')

        # export clusters of protein IDs
        print(f"Exporting clusters to {pcl_fpath}...")
        with open(pcl_fpath, 'w', encoding='UTF-8') as o_file:
            for clst_info in clst_infos:
                o_file.write(' '.join(clst_info) + '\n')
                
        print("Done.")

    finally:
        # remove temporary files
        if os.path.exists(tmp_dpath):
            shutil.rmtree(tmp_dpath)


if __name__ == '__main__':
    main()
