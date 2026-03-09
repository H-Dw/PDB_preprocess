#!/usr/bin/env python3
"""

Usage:
    python pair_chains.py <input.cif or input_dir> <output_dir> [max_workers]

Outputs:
    - Writes PDB pair files under <output_dir>
    - Writes a TSV at <parent_of_output_dir>/interface_residues.tsv with columns:
        pair_file\tinterface_residues\tsequences\tresolution\tdeposition_date
    - Prints summary counters at the end.
"""
import gc
import os
import sys
import itertools
import copy

from tqdm import tqdm
from Bio.PDB import MMCIFParser, PDBParser, Select, PDBIO, MMCIFIO
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
import numpy as np

import torch
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Dict, Any

class ChainSelect(Select):
    def accept_chain(self, chain):
        return chain.get_id() in self.chain_ids

    def __init__(self, chain_ids):
        self.chain_ids = chain_ids

def extract_chain_structure(model, chain_ids, output_path, output_format='cif'):
    if output_format == 'pdb':
        if not output_path.endswith('.pdb'):
            output_path = output_path + '.pdb'
        io = PDBIO()
    else: 
        if not output_path.endswith('.cif'):
            output_path = output_path + '.cif'
        
        io = MMCIFIO()

    io.set_structure(model)
    io.save(output_path, select=ChainSelect(chain_ids))

def get_heavy_atoms(chain):
    return [atom for res in chain for atom in res if atom.get_id()[0] != 'H']

# Three-letter to one-letter amino acid mapping (includes standard and common modified residues)
THREE_TO_ONE = {
    # 20 standard amino acids
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    # Selenoamino acids
    'SEC': 'U',  # Selenocysteine
    'MSE': 'M',  # Selenomethionine -> Met
    # Pyrrolysine
    'PYL': 'O',  # Pyrrolysine
    # Modified cysteine
    'CSS': 'C',  # Disulfide-bonded cysteine
    'CSO': 'C',  # S-hydroxycysteine
    'CSX': 'C',  # S-oxy cysteine
    'CME': 'C',  # S-methyl cysteine
    'CSD': 'C',  # Cysteine sulfinic acid
    'CSW': 'C',  # Cysteine-S-dioxide
    'OCS': 'C',  # Cysteinesulfonic acid
    'CAS': 'C',  # S-dimethylarsenic cysteine
    'CAF': 'C',  # S-dimethylarsinoyl cysteine
    'CYX': 'C',  # Disulfide-bonded cysteine
    'CEA': 'C',  # S-acetyl cysteine
    # Modified serine
    'SEP': 'S',  # Phosphoserine
    'SVA': 'S',  # Serine vanadate
    # Modified threonine
    'TPO': 'T',  # Phosphothreonine
    # Modified tyrosine
    'PTR': 'Y',  # Phosphotyrosine
    'TYS': 'Y',  # Sulfotyrosine
    'TPQ': 'Y',  # 2,4,5-trihydroxyphenylalanine
    # Modified lysine
    'KCX': 'K',  # Lysine carboxylate
    'LLP': 'K',  # Lysine-pyridoxal-5'-phosphate
    'MLY': 'K',  # N-dimethyllysine
    'MLZ': 'K',  # N-methyllysine
    'M3L': 'K',  # N,N,N-trimethyllysine
    'ALY': 'K',  # N-acetyllysine
    # Modified histidine
    'HIC': 'H',  # 4-methylhistidine
    'HIP': 'H',  # Protonated histidine
    'HIE': 'H',  # Epsilon-protonated histidine
    'HID': 'H',  # Delta-protonated histidine
    'HSD': 'H',  # Delta-protonated histidine
    'HSE': 'H',  # Epsilon-protonated histidine
    'HSP': 'H',  # Doubly protonated histidine
    # Ambiguous aspartate/asparagine
    'ASX': 'B',  # Asx (Asp or Asn ambiguous)
    # Ambiguous glutamate/glutamine
    'GLX': 'Z',  # Glx (Glu or Gln ambiguous)
    'PCA': 'E',  # Pyroglutamic acid
    'CGU': 'E',  # Gamma-carboxyglutamate
    # Modified proline
    'HYP': 'P',  # 4-hydroxyproline
    'DPR': 'P',  # D-proline
    # Modified arginine
    'ARN': 'R',  # Omega-nitroarginine
    # Modified methionine
    'MHO': 'M',  # S-oxymethionine
    'SMC': 'C',  # S-methylcysteine
    # Modified leucine
    'NLE': 'L',  # Norleucine
    # Modified valine
    'NVA': 'V',  # Norvaline
    # Other common non-standard amino acids
    'AIB': 'A',  # Alpha-aminoisobutyric acid
    'DAL': 'A',  # D-alanine
    'DLE': 'L',  # D-leucine
    'DLY': 'K',  # D-lysine
    'DVA': 'V',  # D-valine
    'DSN': 'S',  # D-serine
    'DTH': 'T',  # D-threonine
    'DCY': 'C',  # D-cysteine
    'DGL': 'E',  # D-glutamate
    'DAS': 'D',  # D-aspartate
    'DHI': 'H',  # D-histidine
    'DPN': 'F',  # D-phenylalanine
    'DTY': 'Y',  # D-tyrosine
    'DTR': 'W',  # D-tryptophan
    'DAR': 'R',  # D-arginine
    'MEN': 'N',  # N-methylasparagine
    'SAC': 'S',  # N-acetylserine
    'FME': 'M',  # N-formylmethionine
    'ACE': 'A',  # Acetyl group (N-terminus)
    'NH2': 'G',  # Amino group (C-terminus)
}

def get_sequence(chain):
    """Return concatenated one-letter amino acid codes for the chain."""
    sequence = []
    for residue in chain:
        resname = residue.get_resname()
        one_letter = THREE_TO_ONE.get(resname, 'X')
        sequence.append(one_letter)
    return ''.join(sequence)

def find_interface_residues(chain_a, chain_b, threshold=5.0, gpu=False):
    atoms_a = get_heavy_atoms(chain_a)
    atoms_b = get_heavy_atoms(chain_b)
    if not atoms_a or not atoms_b:
        return set(), set()
    coords_a = np.array([atom.coord for atom in atoms_a])
    coords_b = np.array([atom.coord for atom in atoms_b])
    device = 'cuda' if gpu and torch.cuda.is_available() else 'cpu'
    coords_a = torch.tensor(coords_a, device=device)
    coords_b = torch.tensor(coords_b, device=device)
    dist_matrix = torch.cdist(coords_a, coords_b)
    mask = dist_matrix < threshold
    indices_a, indices_b = torch.where(mask)
    # convert torch tensors to python ints and map back to atoms
    interface_a = {atoms_a[int(i)].get_parent() for i in indices_a}
    interface_b = {atoms_b[int(j)].get_parent() for j in indices_b}
    return interface_a, interface_b

def _first_scalar(val):
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            return None
        return str(val[0]).strip()
    return str(val).strip()

DATE_KEYS = [
    '_pdbx_database_status.recvd_initial_deposition_date',
    '_pdbx_vrpt_summary.PDB_deposition_date',
    '_pdbx_database_status.initial_release_date',
    '_pdbx_database_status.date_of_cs_release',
    '_pdbx_database_status.auth_req_rel_date'
]
RES_KEYS = [
    '_reflns.d_resolution_high',
    '_exptl_crystal.d_resolution_high',
    '_refine.ls_d_res_high'
]

def extract_pdb_metadata(pdb_file: str) -> Tuple[float, str]:
    """
    Extract resolution and deposition date from PDB file header.
    Returns: (resolution, deposition_date)
    """
    resolution = None
    deposition_date = None
    
    try:
        with open(pdb_file, 'r') as f:
            for line in f:
                # Resolution from REMARK 2
                if line.startswith('REMARK   2 RESOLUTION.'):
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part == 'RESOLUTION.':
                            try:
                                # Next non-keyword token should be the resolution value
                                for j in range(i+1, len(parts)):
                                    if parts[j] not in ['ANGSTROMS.', 'ANGSTROM', 'NOT', 'APPLICABLE']:
                                        resolution = float(parts[j])
                                        break
                            except (ValueError, IndexError):
                                pass
                            break
                
                # Deposition date from HEADER
                elif line.startswith('HEADER'):
                    # Date is typically at positions 50-59 in format DD-MMM-YY
                    if len(line) > 59:
                        date_str = line[50:59].strip()
                        if date_str:
                            deposition_date = date_str
                
                # Stop reading after ATOM records start
                elif line.startswith('ATOM') or line.startswith('HETATM'):
                    break
    except Exception as e:
        pass
    
    return resolution, deposition_date


def process_structure_file(structure_file: str, output_dir: str, resolution_limit: float = 0.0, chain_limit: int = 0, residue_limit: int = 0, gpu: bool = False, output_format: str = 'cif') -> Dict[str, Any]:
    """
    Process single CIF or PDB file.
    Returns a dict with keys:
      - 'file': basename of structure_file
      - 'rows': list of tuples for TSV rows (pair_file_basename, interface_residues_str, sequences_str, resolution_str, deposition_date_str)
      - 'skipped': bool (skipped due to resolution)
      - 'failed': bool
      - 'error': error message if failed
      - 'pairs_saved': int
    """
    result = {
        'file': os.path.basename(structure_file),
        'rows': [],
        'skipped': False,
        'failed': False,
        'error': None,
        'pairs_saved': 0,
        'pending_saves': []
    }

    is_cif = structure_file.endswith('.cif')
    is_pdb = structure_file.endswith('.pdb')
    
    if not (is_cif or is_pdb):
        result['failed'] = True
        result['error'] = "Unsupported file format (not .cif or .pdb)"
        return result

    # Extract metadata based on file type
    resolution_val = None
    deposition_date = None
    
    if is_cif:
        # read metadata via MMCIF2Dict
        try:
            mmcif_dict = MMCIF2Dict(structure_file)
        except Exception as e:
            result['failed'] = True
            result['error'] = f"MMCIF2Dict read error: {e}"
            return result

        # resolution
        for k in RES_KEYS:
            if k in mmcif_dict:
                res_val = _first_scalar(mmcif_dict[k])
                if res_val:
                    try:
                        resolution_val = float(res_val)
                    except Exception:
                        resolution_val = None
                break

        # deposition date
        for k in DATE_KEYS:
            if k in mmcif_dict:
                deposition_date = _first_scalar(mmcif_dict[k])
                break
    
    elif is_pdb:
        # Extract metadata from PDB file
        try:
            resolution_val, deposition_date = extract_pdb_metadata(structure_file)
        except Exception as e:
            result['failed'] = True
            result['error'] = f"PDB metadata extraction error: {e}"
            return result

    if resolution_limit > 0.0:
        if resolution_val is None:
            result['skipped'] = True
            result['error'] = "missing_or_unparseable_resolution"
            return result

        if resolution_val > resolution_limit:
            result['skipped'] = True
            result['error'] = f"resolution_too_high:{resolution_val}"
            return result

    # parse coordinates (only after metadata/filter)
    try:
        if is_cif:
            parser = MMCIFParser(QUIET=True)
        else:  # is_pdb
            parser = PDBParser(QUIET=True)
        structure = parser.get_structure('structure', structure_file)
    except Exception as e:
        result['failed'] = True
        result['error'] = f"Parser error: {e}"
        return result


    try:
        model0 = next(structure.get_models(), None)
        if model0 is None:
            result['skipped'] = True
            result['error'] = "no_model"
            return result

        num_chains = len(model0)
        num_residues = 0
        for chain in model0:
            num_residues += len(list(chain))

        if chain_limit > 0 and num_residues > 0 and num_chains > chain_limit and num_residues > residue_limit:
        # if num_chains > 9 and num_residues > 1536:
            result['skipped'] = True
            result['error'] = f"filtered_by_chain_residue: chains={num_chains}, residues={num_residues}"
            return result

    except Exception as e:
        result['failed'] = True
        result['error'] = f"Error in chain/residue filtering: {e}"
        return result

    # iterate models
    for model_idx, model in enumerate(structure):
        # filter chains and remove non-standard residues
        chain_ids = []
        for chain in model:
            residues_to_remove = []
            amino_acid_count = 0
            for residue in list(chain):
                if residue.get_id()[0] != ' ' or residue.get_resname() not in [
                    'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE','LEU',
                    'LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'
                ]:
                    residues_to_remove.append(residue)
                else:
                    amino_acid_count += 1
            if amino_acid_count >= 4:
                chain_ids.append(chain.get_id())
                for residue in residues_to_remove:
                    try:
                        chain.detach_child(residue.get_id())
                    except Exception:
                        pass

        if len(chain_ids) < 2:
            continue

        # find interactions
        for chain_a_id, chain_b_id in itertools.combinations(chain_ids, 2):
            try:
                chain_a = model[chain_a_id]
                chain_b = model[chain_b_id]
            except KeyError:
                continue
            interface_a, interface_b = find_interface_residues(chain_a, chain_b, gpu=gpu)
            if interface_a and interface_b:
                file_ext = '.cif' if output_format == 'cif' else '.pdb'
                # Remove both .cif and .pdb extensions
                base_name = os.path.basename(structure_file)
                if base_name.endswith('.cif'):
                    base_name = base_name.replace('.cif', '')
                elif base_name.endswith('.pdb'):
                    base_name = base_name.replace('.pdb', '')
                pair_file = os.path.join(
                    output_dir,
                    f"{base_name}_{chain_a_id}_{chain_b_id}_model{model_idx}{file_ext}"
                )

                
                save_info = {
                    'model': model,
                    'chain_ids': [chain_a_id, chain_b_id],
                    'pair_file': pair_file,
                    'output_format': output_format
                }
                result['pending_saves'].append(save_info)
                
                interface_residues = []
                for res in interface_a:
                    interface_residues.append(f"{chain_a_id}:{res.get_resname()}:{res.get_id()[1]}")
                for res in interface_b:
                    interface_residues.append(f"{chain_b_id}:{res.get_resname()}:{res.get_id()[1]}")
                sequences = [get_sequence(model[chain_a_id]), get_sequence(model[chain_b_id])]
                # Build TSV
                row = (
                    os.path.basename(pair_file),
                    "" if resolution_val is None else str(resolution_val),
                    "" if deposition_date is None else deposition_date,
                    ",".join(interface_residues),
                    ",".join(sequences)
                )
                result['rows'].append(row)
                result['pairs_saved'] += 1

    return result

# -------------------- Batch processing --------------------
def chunked(iterable, size):
    current = []
    for item in iterable:
        current.append(item)
        if len(current) >= size:
            yield current
            current = []
    if current:
        yield current

def main(input_path: str, output_dir: str, tsv: str = None, max_workers: int = None, resolution_limit: float = 0.0, chain_limit: int = 0, residue_limit: int = 0, batch_size: int = 32, gpu: bool = False, output_format: str = 'cif'):
    start_time = time.time()
    output_dir_abs = os.path.abspath(output_dir)
    os.makedirs(output_dir_abs, exist_ok=True)
    parent_dir = os.path.dirname(output_dir_abs)
    tsv_file = os.path.join(parent_dir, "interface_residues.tsv") if tsv is None else tsv

    if not os.path.exists(tsv_file) or os.path.getsize(tsv_file) == 0:
        with open(tsv_file, 'w') as f:
            f.write("pair_file\tresolution\tdeposition_date\tinterface_residues\tsequences\n")

    if os.path.isdir(input_path):
        structure_files = []
        for root, dirs, files in os.walk(input_path):
            for f in files:
                if f.endswith('.cif') or f.endswith('.pdb'):
                    structure_files.append(os.path.join(root, f))
    else:
        structure_files = [input_path] if (input_path.endswith('.cif') or input_path.endswith('.pdb')) else []


    total_files_found = len(structure_files)
    print(f"Found {total_files_found} structure files (.cif/.pdb) to process in '{input_path}'")


    files_processed_success = 0
    files_skipped = 0
    files_failed = 0
    total_pairs_saved = 0

    if total_files_found == 0:
        print("No structure files (.cif/.pdb) found. Exiting.")
        return
    
    pbar = tqdm(total=total_files_found, desc="Processing structure files")

    pending_saves = []  # Collect data to save

    for file_batch in chunked(structure_files, batch_size):
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(process_structure_file, f, output_dir_abs, resolution_limit, chain_limit, residue_limit, gpu, output_format): f for f in file_batch}

                for future in as_completed(futures):
                    structure_file = futures[future]
                    try:
                        res = future.result()
                    except Exception as e:
                        print(f"Unexpected failure processing {structure_file}: {e}")
                        files_failed += 1
                        pbar.update(1)
                        continue


                    if res.get('failed'):
                        files_failed += 1
                        print(f"Failed: {res['file']}: {res.get('error')}")
                        pbar.update(1)
                        continue
                    if res.get('skipped'):
                        files_skipped += 1
                        print(f"Skipped: {res['file']} ({res.get('error')})")
                        pbar.update(1)
                        continue

                    rows = res.get('rows', [])
                    if rows:
                        with open(tsv_file, 'a') as f:
                            for row in rows:
                                f.write("\t".join(row) + "\n")
                        files_processed_success += 1
                        total_pairs_saved += res.get('pairs_saved', 0)
                        print(f"Processed: {res['file']} -> {len(rows)} pair(s)")
                        
                        pending_saves.extend(res.get('pending_saves', []))
                    else:
                        files_processed_success += 1
                        print(f"Processed (no interactions): {res['file']}")
                    pbar.update(1)
        except Exception as e:
            print(f"Batch processing error: {e}")
            pbar.update(len(file_batch))

        if pending_saves:
            save_pbar = tqdm(total=len(pending_saves), desc="Saving chain pairs", leave=False)
            for save_info in pending_saves:
                try:
                    extract_chain_structure(
                        save_info['model'],
                        save_info['chain_ids'],
                        save_info['pair_file'],
                        save_info['output_format']
                    )
                except Exception as e:
                    print(f"Failed to save {save_info['pair_file']}: {e}")
                save_pbar.update(1)
            save_pbar.close()
            pending_saves = []

        gc.collect()
        if gpu and torch.cuda.is_available():
            torch.cuda.empty_cache()

    pbar.close()
        
    elapsed = time.time() - start_time
    print("\n=== SUMMARY ===")
    print(f"Total structure files found:      {total_files_found}")
    print(f"Files processed successfully:     {files_processed_success}")
    print(f"Files skipped:                    {files_skipped}")
    print(f"Files failed:                     {files_failed}")
    print(f"Total interface pair files saved: {total_pairs_saved}")
    print(f"Time elapsed: {elapsed:.2f} seconds")
    print(f"TSV output: {tsv_file}")



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Process protein chain pairs from CIF/PDB files.')
    parser.add_argument('input_path', type=str, help='Input CIF/PDB file or directory containing structure files')
    parser.add_argument('output_dir', type=str, help='Output directory for pair files')

    parser.add_argument('--tsv', type=str, default=None, help='Output tsv format table for pair files')
    parser.add_argument('--works', type=int, default=None, help='Maximum number of worker threads (optional)')
    parser.add_argument('--gpu', type=bool, default=False, help='Use GPU for processing (optional)')
    parser.add_argument('--resolution_limit', type=float, default=0.0, help='Resolution limit for processing (optional)')
    parser.add_argument('--chain_limit', type=int, default=9, help='Chains limit for processing (optional)')
    parser.add_argument('--residue_limit', type=int, default=1536, help='Residues limit for processing (optional)')
    parser.add_argument('--output_format', type=str, default='cif', choices=['cif', 'pdb'], 
                        help='Output format: cif or pdb (default: cif)')
    parser.add_argument('--batch_size', type=int, default=32, 
                        help='Batch size for processing files (default: 32)')
    args = parser.parse_args()

    main(
        input_path = args.input_path, 
        output_dir = args.output_dir, 
        tsv = args.tsv, 
        max_workers = args.works, 
        gpu = args.gpu, 
        resolution_limit = args.resolution_limit,
        chain_limit = args.chain_limit,
        residue_limit=  args.residue_limit,
        output_format = args.output_format,
        batch_size = args.batch_size,
    )
