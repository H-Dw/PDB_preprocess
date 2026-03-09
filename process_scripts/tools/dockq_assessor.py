"""Assessor for decoy PDB files for multimer using DockQ logic."""

import logging
import numpy as np
import torch
from Bio.PDB import PDBParser, Polypeptide
from Bio.SVDSuperimposer import SVDSuperimposer


class DockQAssessor():
    """Assessor docking quality for protein-protein docking models using DockQ logic.
    Available evaluation metrics:
    > DockQ
    > Fnat
    > LRMS
    > iRMS
    """
    def __init__(self):
        """Constructor function."""
        self.metric_names = ['DockQ', 'Fnat', 'iRMS', 'LRMS']

    def run(self, pdb_fpath_natv, pdb_fpath_decy, receptor_chains=None, ligand_chains=None):
        """Run the assessor to compute DockQ score.

        Args:
        * pdb_fpath_natv: path to the native PDB file
        * pdb_fpath_decy: path to the decoy PDB file
        * receptor_chains: list of receptor chain IDs
        * ligand_chains: list of ligand chain IDs

        Returns:
        * metrics_dict: dict of evaluation metric values (key: metric name)
        """

        # Parse PDBs
        parser = PDBParser(QUIET=True)
        try:
            struct_natv = parser.get_structure('natv', pdb_fpath_natv)
            struct_decy = parser.get_structure('decy', pdb_fpath_decy)
        except Exception as e:
            logging.error(f"Failed to parse PDBs: {e}")
            raise e

        model_natv = struct_natv[0]
        model_decy = struct_decy[0]

        # Identify chains if not provided
        all_chains = [c.id for c in model_natv]
        if receptor_chains is None or ligand_chains is None:
            if len(all_chains) < 2:
                logging.warning("Less than 2 chains found, cannot calculate DockQ.")
                return {k: 0.0 for k in self.metric_names}
            # Default: first chain is ligand, rest are receptor
            ligand_chains = [all_chains[0]]
            receptor_chains = all_chains[1:]

        # Helper to extract atoms
        def get_atoms(model, chain_ids):
            atoms = []
            coords = []
            for cid in chain_ids:
                if cid not in model:
                    continue
                chain = model[cid]
                for residue in chain:
                    # Consider all amino acids (including MSE, etc.)
                    if not Polypeptide.is_aa(residue, standard=False):
                        continue

                    for atom in residue:
                        # Skip Hydrogen
                        if atom.element == 'H':
                            continue

                        atoms.append(atom)
                        coords.append(atom.get_coord())
            return atoms, np.array(coords) if len(coords) > 0 else np.empty((0, 3))

        # Get all heavy atoms for Native
        rec_atoms_natv, rec_coords_natv = get_atoms(model_natv, receptor_chains)
        lig_atoms_natv, lig_coords_natv = get_atoms(model_natv, ligand_chains)

        if len(rec_coords_natv) == 0 or len(lig_coords_natv) == 0:
            logging.warning(f"Missing atoms in native structure for chains {receptor_chains} or {ligand_chains}")
            return {k: 0.0 for k in self.metric_names}

        # Calculate distance matrix (Native)
        # Use torch.cdist for reliable Euclidean distance (Double precision)
        t_rec_natv = torch.from_numpy(rec_coords_natv).double()
        t_lig_natv = torch.from_numpy(lig_coords_natv).double()
        dists_natv = torch.cdist(t_rec_natv, t_lig_natv).numpy()

        # --- 1. Fnat (Threshold 5.0A, Residue-Residue) ---
        native_contacts = set()
        # Find pairs with distance < 5.0A
        r_indices, l_indices = np.where(dists_natv < 5.0)
        for r_idx, l_idx in zip(r_indices, l_indices):
            r_res = rec_atoms_natv[r_idx].get_parent()
            l_res = lig_atoms_natv[l_idx].get_parent()
            # Key: (chain_id, res_num, ins_code) - Ignore hetero flag to match MSE with MET
            r_key = (r_res.get_parent().id, r_res.id[1], r_res.id[2])
            l_key = (l_res.get_parent().id, l_res.id[1], l_res.id[2])
            native_contacts.add((r_key, l_key))

        if len(native_contacts) == 0:
            logging.warning("No native contacts found.")
            return {k: 0.0 for k in self.metric_names}

        # Get all heavy atoms for Decoy
        rec_atoms_decy, rec_coords_decy = get_atoms(model_decy, receptor_chains)
        lig_atoms_decy, lig_coords_decy = get_atoms(model_decy, ligand_chains)

        if len(rec_coords_decy) == 0 or len(lig_coords_decy) == 0:
            logging.warning("Missing atoms in decoy structure.")
            return {k: 0.0 for k in self.metric_names}

        t_rec_decy = torch.from_numpy(rec_coords_decy).double()
        t_lig_decy = torch.from_numpy(lig_coords_decy).double()
        dists_decy = torch.cdist(t_rec_decy, t_lig_decy).numpy()

        decy_contacts = set()
        r_indices_decy, l_indices_decy = np.where(dists_decy < 5.0)
        for r_idx, l_idx in zip(r_indices_decy, l_indices_decy):
            r_res = rec_atoms_decy[r_idx].get_parent()
            l_res = lig_atoms_decy[l_idx].get_parent()
            r_key = (r_res.get_parent().id, r_res.id[1], r_res.id[2])
            l_key = (l_res.get_parent().id, l_res.id[1], l_res.id[2])
            decy_contacts.add((r_key, l_key))

        intersection = native_contacts.intersection(decy_contacts)
        fnat = len(intersection) / len(native_contacts)

        # --- Helper for RMSD calculations ---
        def get_common_bb_coords(residues_natv, model_decy):
            """Get backbone coordinates for common residues and atoms."""
            coords_natv = []
            coords_decy = []
            bb_names = ['N', 'CA', 'C', 'O']

            # Sort native residues to ensure consistent order
            # Sort by (chain_id, res_num, ins_code)
            sorted_natv = sorted(list(residues_natv), key=lambda r: (r.get_parent().id, r.id[1], r.id[2]))

            for res_n in sorted_natv:
                cid = res_n.get_parent().id
                # Use (res_num, ins_code) for lookup
                rid_n = (res_n.id[1], res_n.id[2])

                # Check if residue exists in decoy (ignoring hetero flag)
                if cid in model_decy:
                    chain_d = model_decy[cid]
                    # Find residue with same number and insertion code
                    # We can't use chain_d[id] directly because we don't know the hetero flag of decoy residue
                    # But usually decoy (from AF2) has standard residues (hetero=' ').
                    # Let's try to find it.
                    res_d = None
                    # Fast path: try standard ID
                    std_id = (' ', rid_n[0], rid_n[1])
                    if chain_d.has_id(std_id):
                        res_d = chain_d[std_id]
                    else:
                        # Slow path: iterate (should be rare for decoy)
                        for r in chain_d:
                            if r.id[1] == rid_n[0] and r.id[2] == rid_n[1]:
                                res_d = r
                                break

                    if res_d:
                        # Check for common backbone atoms
                        for name in bb_names:
                            if name in res_n and name in res_d:
                                coords_natv.append(res_n[name].get_coord())
                                coords_decy.append(res_d[name].get_coord())

            return np.array(coords_natv), np.array(coords_decy)

        # --- 2. iRMS (Threshold 10.0A for definition, Backbone RMSD) ---
        # Identify interface residues in Native (dist < 10.0)
        r_indices_int, l_indices_int = np.where(dists_natv < 10.0)
        interface_res_natv = set()
        for r_idx, l_idx in zip(r_indices_int, l_indices_int):
            interface_res_natv.add(rec_atoms_natv[r_idx].get_parent())
            interface_res_natv.add(lig_atoms_natv[l_idx].get_parent())

        coords_int_natv, coords_int_decy = get_common_bb_coords(interface_res_natv, model_decy)

        if len(coords_int_natv) > 0:
            sup = SVDSuperimposer()
            sup.set(coords_int_natv, coords_int_decy)
            sup.run()
            irms = sup.get_rms()
        else:
            logging.warning("No common interface residues found for iRMS.")
            irms = 0.0

        # --- 3. LRMS (Receptor Backbone Superposition, Ligand Backbone RMSD) ---
        # Get all receptor backbone
        all_rec_natv = []
        for cid in receptor_chains:
            if cid in model_natv:
                # Use standard=False to include MSE etc.
                all_rec_natv.extend([r for r in model_natv[cid] if Polypeptide.is_aa(r, standard=False)])

        coords_rec_natv, coords_rec_decy = get_common_bb_coords(all_rec_natv, model_decy)

        # Get all ligand backbone
        all_lig_natv = []
        for cid in ligand_chains:
            if cid in model_natv:
                all_lig_natv.extend([r for r in model_natv[cid] if Polypeptide.is_aa(r, standard=False)])

        coords_lig_natv, coords_lig_decy = get_common_bb_coords(all_lig_natv, model_decy)

        if len(coords_rec_natv) > 0 and len(coords_lig_natv) > 0:
            # Superimpose Receptor
            sup = SVDSuperimposer()
            sup.set(coords_rec_natv, coords_rec_decy)
            sup.run()
            rot, tran = sup.get_rotran()

            # Apply transform to Ligand Decoy
            coords_lig_decy_transformed = np.dot(coords_lig_decy, rot) + tran

            # Calculate RMSD manually
            diff = coords_lig_decy_transformed - coords_lig_natv
            lrms = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
        else:
            logging.warning("No common backbone residues found for LRMS.")
            lrms = 0.0  # Again, questionable default.

        # 4. DockQ
        dockq = (fnat + 1/(1+(irms/1.5)**2) + 1/(1+(lrms/8.5)**2)) / 3

        return {
            'DockQ': dockq,
            'Fnat': fnat,
            'iRMS': irms,
            'LRMS': lrms
        }
