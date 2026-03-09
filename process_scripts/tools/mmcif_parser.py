"""Parser for mmCIF files."""

import gzip
import io
import logging
import dataclasses
import functools
import collections
from collections import OrderedDict
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
import numpy as np
from Bio import PDB


from utils import get_md5sum
from tools.prot_constants import (
    RESD_NAMES_1C,
    RESD_MAP_1TO3,
    RESD_MAP_3TO1,
    N_ATOMS_PER_RESD,
    ATOM_NAMES_PER_RESD,
    ATOM_TYPES,
    ATOM_ORDER,
    ATOM_TYPE_NUM
)

# Type aliases:
ChainId = str
PdbHeader = Mapping[str, Any]
PdbStructure = PDB.Structure.Structure
SeqRes = str
MmCIFDict = Mapping[str, Sequence[str]]


# Extended mapping to support non-standard amino acids
PROTEIN_LETTERS_3TO1_EXTENDED = {
    **RESD_MAP_3TO1,
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
}


class Error(Exception):
    """General-purpose errors used throughout the data pipeline"""


class MultipleChainsError(Error):
    """An error indicating that multiple chains were found for a given ID."""


@dataclasses.dataclass(frozen=True)
class Monomer:
    id: str
    num: int


# Note - mmCIF format provides no guarantees on the type of author-assigned
# sequence numbers. They need not be integers.
@dataclasses.dataclass(frozen=True)
class AtomSite:
    residue_name: str
    author_chain_id: str
    mmcif_chain_id: str
    author_seq_num: str
    mmcif_seq_num: int
    insertion_code: str
    hetatm_atom: str
    model_num: int


# Used to map SEQRES index to a residue in the structure.
@dataclasses.dataclass(frozen=True)
class ResiduePosition:
    chain_id: str
    residue_number: int
    insertion_code: str


@dataclasses.dataclass(frozen=True)
class ResidueAtPosition:
    position: Optional[ResiduePosition]
    name: str
    is_missing: bool
    hetflag: str


@dataclasses.dataclass(frozen=True)
class MmcifObject:
    """Representation of a parsed mmCIF file.

    Contains:
      file_id: A meaningful name, e.g. a pdb_id. Should be unique amongst all
        files being processed.
      header: Biopython header.
      structure: Biopython structure.
      chain_to_seqres: Dict mapping chain_id to 1 letter amino acid sequence. E.g.
        {'A': 'ABCDEFG'}
      seqres_to_structure: Dict; for each chain_id contains a mapping between
        SEQRES index and a ResidueAtPosition. e.g. {'A': {0: ResidueAtPosition,
                                                          1: ResidueAtPosition,
                                                          ...}}
      raw_string: The raw string used to construct the MmcifObject.
    """

    file_id: str
    header: PdbHeader
    structure: PdbStructure
    chain_to_seqres: Mapping[ChainId, SeqRes]
    seqres_to_structure: Mapping[ChainId, Mapping[int, ResidueAtPosition]]
    raw_string: Any


@dataclasses.dataclass(frozen=True)
class ParsingResult:
    """Returned by the parse function.

    Contains:
      mmcif_object: A MmcifObject, may be None if no chain could be successfully
        parsed.
      errors: A dict mapping (file_id, chain_id) to any exception generated.
    """

    mmcif_object: Optional[MmcifObject]
    errors: Mapping[Tuple[str, str], Any]


class ParseError(Exception):
    """An error indicating that an mmCIF file could not be parsed."""


def mmcif_loop_to_list(
    prefix: str, parsed_info: MmCIFDict
) -> Sequence[Mapping[str, str]]:
    """Extracts loop associated with a prefix from mmCIF data as a list.

    Reference for loop_ in mmCIF:
      http://mmcif.wwpdb.org/docs/tutorials/mechanics/pdbx-mmcif-syntax.html

    Args:
      prefix: Prefix shared by each of the data items in the loop.
        e.g. '_entity_poly_seq.', where the data items are _entity_poly_seq.num,
        _entity_poly_seq.mon_id. Should include the trailing period.
      parsed_info: A dict of parsed mmCIF data, e.g. _mmcif_dict from a Biopython
        parser.

    Returns:
      Returns a list of dicts; each dict represents 1 entry from an mmCIF loop.
    """
    cols = []
    data = []
    for key, value in parsed_info.items():
        if key.startswith(prefix):
            cols.append(key)
            data.append(value)

    assert all([len(xs) == len(data[0]) for xs in data]), (
        "mmCIF error: Not all loops are the same length: %s" % cols
    )

    return [dict(zip(cols, xs)) for xs in zip(*data)]


def mmcif_loop_to_dict(
    prefix: str,
    index: str,
    parsed_info: MmCIFDict,
) -> Mapping[str, Mapping[str, str]]:
    """Extracts loop associated with a prefix from mmCIF data as a dictionary.

    Args:
      prefix: Prefix shared by each of the data items in the loop.
        e.g. '_entity_poly_seq.', where the data items are _entity_poly_seq.num,
        _entity_poly_seq.mon_id. Should include the trailing period.
      index: Which item of loop data should serve as the key.
      parsed_info: A dict of parsed mmCIF data, e.g. _mmcif_dict from a Biopython
        parser.

    Returns:
      Returns a dict of dicts; each dict represents 1 entry from an mmCIF loop,
      indexed by the index column.
    """
    entries = mmcif_loop_to_list(prefix, parsed_info)
    return {entry[index]: entry for entry in entries}


@functools.lru_cache(16, typed=False)
def parse(
    *, file_id: str, mmcif_string: str, catch_all_errors: bool = True
) -> ParsingResult:
    """Entry point, parses an mmcif_string.

    Args:
      file_id: A string identifier for this file. Should be unique within the
        collection of files being processed.
      mmcif_string: Contents of an mmCIF file.
      catch_all_errors: If True, all exceptions are caught and error messages are
        returned as part of the ParsingResult. If False exceptions will be allowed
        to propagate.

    Returns:
      A ParsingResult.
    """
    errors = {}
    try:
        parser = PDB.MMCIFParser(QUIET=True)
        handle = io.StringIO(mmcif_string)
        full_structure = parser.get_structure("", handle)
        first_model_structure = _get_first_model(full_structure)
        # Extract the _mmcif_dict from the parser, which contains useful fields not
        # reflected in the Biopython structure.
        parsed_info = parser._mmcif_dict  # pylint:disable=protected-access

        # Ensure all values are lists, even if singletons.
        for key, value in parsed_info.items():
            if not isinstance(value, list):
                parsed_info[key] = [value]

        header = _get_header(parsed_info)

        # Determine the protein chains, and their start numbers according to the
        # internal mmCIF numbering scheme (likely but not guaranteed to be 1).
        valid_chains = _get_protein_chains(parsed_info=parsed_info)
        if not valid_chains:
            return ParsingResult(
                None, {(file_id, ""): "No protein chains found in this file."}
            )
        seq_start_num = {
            chain_id: min([monomer.num for monomer in seq])
            for chain_id, seq in valid_chains.items()
        }

        # Loop over the atoms for which we have coordinates. Populate two mappings:
        # -mmcif_to_author_chain_id (maps internal mmCIF chain ids to chain ids used
        # the authors / Biopython).
        # -seq_to_structure_mappings (maps idx into sequence to ResidueAtPosition).
        mmcif_to_author_chain_id = {}
        seq_to_structure_mappings = {}
        for atom in _get_atom_site_list(parsed_info):
            if atom.model_num != "1":
                # We only process the first model at the moment.
                continue

            mmcif_to_author_chain_id[atom.mmcif_chain_id] = atom.author_chain_id

            if atom.mmcif_chain_id in valid_chains:
                hetflag = " "
                if atom.hetatm_atom == "HETATM":
                    # Water atoms are assigned a special hetflag of W in Biopython. We
                    # need to do the same, so that this hetflag can be used to fetch
                    # a residue from the Biopython structure by id.
                    if atom.residue_name in ("HOH", "WAT"):
                        hetflag = "W"
                    else:
                        hetflag = "H_" + atom.residue_name
                insertion_code = atom.insertion_code
                if not _is_set(atom.insertion_code):
                    insertion_code = " "
                position = ResiduePosition(
                    chain_id=atom.author_chain_id,
                    residue_number=int(atom.author_seq_num),
                    insertion_code=insertion_code,
                )
                seq_idx = (
                    int(atom.mmcif_seq_num) - seq_start_num[atom.mmcif_chain_id]
                )
                current = seq_to_structure_mappings.get(
                    atom.author_chain_id, {}
                )
                current[seq_idx] = ResidueAtPosition(
                    position=position,
                    name=atom.residue_name,
                    is_missing=False,
                    hetflag=hetflag,
                )
                seq_to_structure_mappings[atom.author_chain_id] = current

        # Add chain to entity mapping to header
        struct_asyms = mmcif_loop_to_list("_struct_asym.", parsed_info)
        mmcif_chain_to_entity = {item["_struct_asym.id"]: item["_struct_asym.entity_id"] for item in struct_asyms}
        
        author_chain_to_entity = {}
        for mmcif_chain, author_chain in mmcif_to_author_chain_id.items():
            if mmcif_chain in mmcif_chain_to_entity:
                author_chain_to_entity[author_chain] = mmcif_chain_to_entity[mmcif_chain]
        
        header['chain_to_entity'] = author_chain_to_entity

        # Add missing residue information to seq_to_structure_mappings.
        for chain_id, seq_info in valid_chains.items():
            author_chain = mmcif_to_author_chain_id[chain_id]
            current_mapping = seq_to_structure_mappings[author_chain]
            for idx, monomer in enumerate(seq_info):
                if idx not in current_mapping:
                    current_mapping[idx] = ResidueAtPosition(
                        position=None,
                        name=monomer.id,
                        is_missing=True,
                        hetflag=" ",
                    )

        author_chain_to_sequence = {}
        for chain_id, seq_info in valid_chains.items():
            author_chain = mmcif_to_author_chain_id[chain_id]
            seq = []
            for monomer in seq_info:
                code = PROTEIN_LETTERS_3TO1_EXTENDED.get(monomer.id, "X")
                seq.append(code if len(code) == 1 else "X")
            seq = "".join(seq)
            author_chain_to_sequence[author_chain] = seq

        mmcif_object = MmcifObject(
            file_id=file_id,
            header=header,
            structure=first_model_structure,
            chain_to_seqres=author_chain_to_sequence,
            seqres_to_structure=seq_to_structure_mappings,
            raw_string=parsed_info,
        )

        return ParsingResult(mmcif_object=mmcif_object, errors=errors)
    except Exception as e:  # pylint:disable=broad-except
        errors[(file_id, "")] = e
        if not catch_all_errors:
            raise
        return ParsingResult(mmcif_object=None, errors=errors)


def _get_first_model(structure: PdbStructure) -> PdbStructure:
    """Returns the first model in a Biopython structure."""
    return next(structure.get_models())


_MIN_LENGTH_OF_CHAIN_TO_BE_COUNTED_AS_PEPTIDE = 21


def get_release_date(parsed_info: MmCIFDict) -> str:
    """Returns the oldest revision date."""
    revision_dates = parsed_info["_pdbx_audit_revision_history.revision_date"]
    return min(revision_dates)


def _get_entity_info(parsed_info: MmCIFDict) -> Mapping[str, Any]:
    """Extracts entity information."""
    info = {}

    # Entity Poly Type & Sequences
    if "_entity_poly.entity_id" in parsed_info:
        entities = mmcif_loop_to_list("_entity_poly.", parsed_info)
        entity_poly_type = {}
        sequences = {}
        for entity in entities:
            entity_id = entity["_entity_poly.entity_id"]
            poly_type = entity["_entity_poly.type"]
            # Try canonical sequence first, then regular sequence
            seq = entity.get("_entity_poly.pdbx_seq_one_letter_code_can", "")
            if not seq or seq == "?":
                seq = entity.get("_entity_poly.pdbx_seq_one_letter_code", "")

            # Clean sequence
            seq = seq.replace("\n", "").replace(";", "")

            entity_poly_type[entity_id] = poly_type
            sequences[entity_id] = seq

        info["entity_poly_type"] = entity_poly_type
        info["sequences"] = sequences

    return info


def _get_header(parsed_info: MmCIFDict) -> PdbHeader:
    """Returns a basic header containing method, release date and resolution."""
    header = {}

    experiments = mmcif_loop_to_list("_exptl.", parsed_info)
    header["structure_method"] = ",".join(
        [experiment["_exptl.method"].lower() for experiment in experiments]
    )

    # Note: The release_date here corresponds to the oldest revision. We prefer to
    # use this for dataset filtering over the deposition_date.
    if "_pdbx_audit_revision_history.revision_date" in parsed_info:
        header["release_date"] = get_release_date(parsed_info)
    else:
        logging.warning(
            "Could not determine release_date: %s", parsed_info["_entry.id"]
        )

    header["resolution"] = 0.00
    for res_key in (
        "_refine.ls_d_res_high",
        "_em_3d_reconstruction.resolution",
        "_reflns.d_resolution_high",
    ):
        if res_key in parsed_info:
            try:
                raw_resolution = parsed_info[res_key][0]
                header["resolution"] = float(raw_resolution)
                break
            except ValueError:
                logging.debug(
                    "Invalid resolution format: %s", parsed_info[res_key]
                )

    # Add assembly info
    if "_pdbx_struct_assembly.id" in parsed_info:
        header["assembly_id"] = parsed_info["_pdbx_struct_assembly.id"][0]
        if "_pdbx_struct_assembly.details" in parsed_info:
            header["assembly_details"] = parsed_info["_pdbx_struct_assembly.details"][0]
        if "_pdbx_struct_assembly.oligomeric_count" in parsed_info:
            try:
                header["num_assembly_polymer_chains"] = int(parsed_info["_pdbx_struct_assembly.oligomeric_count"][0])
            except ValueError:
                pass

    # Add entity info
    entity_info = _get_entity_info(parsed_info)
    header.update(entity_info)

    return header


def _get_atom_site_list(parsed_info: MmCIFDict) -> Sequence[AtomSite]:
    """Returns list of atom sites; contains data not present in the structure."""
    return [
        AtomSite(*site)
        for site in zip(  # pylint:disable=g-complex-comprehension
            parsed_info["_atom_site.label_comp_id"],
            parsed_info["_atom_site.auth_asym_id"],
            parsed_info["_atom_site.label_asym_id"],
            parsed_info["_atom_site.auth_seq_id"],
            parsed_info["_atom_site.label_seq_id"],
            parsed_info["_atom_site.pdbx_PDB_ins_code"],
            parsed_info["_atom_site.group_PDB"],
            parsed_info["_atom_site.pdbx_PDB_model_num"],
        )
    ]


def _get_protein_chains(
    *, parsed_info: Mapping[str, Any]
) -> Mapping[ChainId, Sequence[Monomer]]:
    """Extracts polymer information for protein chains only.

    Args:
      parsed_info: _mmcif_dict produced by the Biopython parser.

    Returns:
      A dict mapping mmcif chain id to a list of Monomers.
    """
    # Get polymer information for each entity in the structure.
    entity_poly_seqs = mmcif_loop_to_list("_entity_poly_seq.", parsed_info)

    polymers = collections.defaultdict(list)
    for entity_poly_seq in entity_poly_seqs:
        polymers[entity_poly_seq["_entity_poly_seq.entity_id"]].append(
            Monomer(
                id=entity_poly_seq["_entity_poly_seq.mon_id"],
                num=int(entity_poly_seq["_entity_poly_seq.num"]),
            )
        )

    # Get chemical compositions. Will allow us to identify which of these polymers
    # are proteins.
    chem_comps = mmcif_loop_to_dict("_chem_comp.", "_chem_comp.id", parsed_info)

    # Get chains information for each entity. Necessary so that we can return a
    # dict keyed on chain id rather than entity.
    struct_asyms = mmcif_loop_to_list("_struct_asym.", parsed_info)

    entity_to_mmcif_chains = collections.defaultdict(list)
    for struct_asym in struct_asyms:
        chain_id = struct_asym["_struct_asym.id"]
        entity_id = struct_asym["_struct_asym.entity_id"]
        entity_to_mmcif_chains[entity_id].append(chain_id)

    # Identify and return the valid protein chains.
    valid_chains = {}
    for entity_id, seq_info in polymers.items():
        chain_ids = entity_to_mmcif_chains[entity_id]

        # Reject polymers without any peptide-like components, such as DNA/RNA.
        if any(
            [
                "peptide" in chem_comps[monomer.id]["_chem_comp.type"]
                for monomer in seq_info
            ]
        ):
            for chain_id in chain_ids:
                valid_chains[chain_id] = seq_info
    return valid_chains


def _is_set(data: str) -> bool:
    """Returns False if data is a special mmCIF character indicating 'unset'."""
    return data not in (".", "?")


def get_atom_coords(
    mmcif_object: MmcifObject,
    chain_id: str,
    _zero_center_positions: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    # Locate the right chain
    chains = list(mmcif_object.structure.get_chains())
    relevant_chains = [c for c in chains if c.id == chain_id]
    if len(relevant_chains) != 1:
        raise MultipleChainsError(
            f"Expected exactly one chain in structure with id {chain_id}."
        )
    chain = relevant_chains[0]

    # Extract the coordinates
    num_res = len(mmcif_object.chain_to_seqres[chain_id])
    all_atom_positions = np.zeros(
        [num_res, ATOM_TYPE_NUM, 3], dtype=np.float32
    )
    all_atom_mask = np.zeros(
        [num_res, ATOM_TYPE_NUM], dtype=np.float32
    )
    for res_index in range(num_res):
        pos = np.zeros([ATOM_TYPE_NUM, 3], dtype=np.float32)
        mask = np.zeros([ATOM_TYPE_NUM], dtype=np.float32)
        res_at_position = mmcif_object.seqres_to_structure[chain_id][res_index]
        if not res_at_position.is_missing:
            res = chain[
                (
                    res_at_position.hetflag,
                    res_at_position.position.residue_number,
                    res_at_position.position.insertion_code,
                )
            ]
            for atom in res.get_atoms():
                atom_name = atom.get_name()
                x, y, z = atom.get_coord()
                if atom_name in ATOM_ORDER.keys():
                    pos[ATOM_ORDER[atom_name]] = [x, y, z]
                    mask[ATOM_ORDER[atom_name]] = 1.0
                elif atom_name.upper() == "SE" and res.get_resname() == "MSE":
                    # Put the coords of the selenium atom in the sulphur column
                    pos[ATOM_ORDER["SD"]] = [x, y, z]
                    mask[ATOM_ORDER["SD"]] = 1.0

            # Fix naming errors in arginine residues where NH2 is incorrectly
            # assigned to be closer to CD than NH1
            cd = ATOM_ORDER['CD']
            nh1 = ATOM_ORDER['NH1']
            nh2 = ATOM_ORDER['NH2']
            if(
                res.get_resname() == 'ARG' and
                all(mask[atom_index] for atom_index in (cd, nh1, nh2)) and
                (np.linalg.norm(pos[nh1] - pos[cd]) >
                 np.linalg.norm(pos[nh2] - pos[cd]))
            ):
                pos[nh1], pos[nh2] = pos[nh2].copy(), pos[nh1].copy()
                mask[nh1], mask[nh2] = mask[nh2].copy(), mask[nh1].copy()

        all_atom_positions[res_index] = pos
        all_atom_mask[res_index] = mask

    if _zero_center_positions:
        binary_mask = all_atom_mask.astype(bool)
        translation_vec = all_atom_positions[binary_mask].mean(axis=0)
        all_atom_positions[binary_mask] -= translation_vec

    return all_atom_positions, all_atom_mask


class mmCIFParseError(Exception):
    """Exceptions raised when parsing a mmCIF file."""


class mmCIFParser():
    """Parser for mmCIF files."""

    def __init__(self):
        """Constructor function."""

        pass

    @classmethod
    def load(cls, path, chain_id=None):
        """Parse the protein data from mmCIF file.

        Args:
        * path: path to the mmCIF file (could be GZIP-compressed)
        * chain_id: (optional) chain ID (if set to None, then all the chains will be returned)

        Returns:
        * prot_data: dict of amino-acid sequences, atom coordinates & validness masks
        * meta_data: dict of meta information from the header (method, release date, and resolution)
        * error_msg: error message (None: no error)
        """

        try:
            # read the whole mmCIF file
            if path.endswith('.cif'):
                with open(path, 'r', encoding='UTF-8') as i_file:
                    mmcif_string = i_file.read()
            elif path.endswith('.cif.gz'):
                with gzip.open(path, 'rt') as i_file:
                    mmcif_string = i_file.read()
            else:
                raise mmCIFParseError('UNRECOGNIZED_FILE_FORMAT')

            # parse the mmCIF file
            file_id = get_md5sum(path)
            outputs = parse(file_id=file_id, mmcif_string=mmcif_string)
            mmcif_object = outputs.mmcif_object
            if mmcif_object is None:
                raise mmCIFParseError(list(outputs.errors.values())[0])
            meta_data = mmcif_object.header
            chain_ids = sorted(list(mmcif_object.chain_to_seqres.keys()))

            # parse detailed data for each chain (or only for the specified chain)
            prot_data = OrderedDict()
            if chain_id is not None:
                if chain_id not in chain_ids:
                    raise mmCIFParseError('CHAIN_ID_NOT_FOUND')
                prot_data[chain_id] = cls.__get_chain_data(mmcif_object, chain_id)
            else:
                for chain_id in chain_ids:
                    prot_data[chain_id] = cls.__get_chain_data(mmcif_object, chain_id)

            # set the error message to None
            error_msg = None
        except mmCIFParseError as error:
            prot_data, meta_data, error_msg = None, None, error

        return prot_data, meta_data, error_msg

    @classmethod
    def __get_chain_data(cls, mmcif_object, chain_id):
        """Get data for the specified chain ID."""

        # check whether the amino-acid sequence contains unexpected token(s)
        aa_seq = mmcif_object.chain_to_seqres[chain_id]
        if len(set(aa_seq) - set(RESD_NAMES_1C + ['X'])) != 0:
            raise mmCIFParseError('UNEXPECTED_AA_TYPE')

        # parse 3D coordinates in the atom37 format
        cord_tns_np, cmsk_mat_np = get_atom_coords(mmcif_object, chain_id)
        cord_tns = torch.tensor(cord_tns_np, dtype=torch.float32)
        cmsk_mat = torch.tensor(cmsk_mat_np, dtype=torch.int8)

        # convert 3D coordinates into the atom14 format
        n_resds = len(aa_seq)
        cord_tns_at14 = torch.zeros((n_resds, N_ATOMS_PER_RESD, 3), dtype=torch.float32)
        cmsk_mat_at14 = torch.zeros((n_resds, N_ATOMS_PER_RESD), dtype=torch.int8)
        for idx_resd, resd_name_1c in enumerate(aa_seq):
            if resd_name_1c == 'X':
                continue  # skip 3D coordinates related to this residue
            atom_names = ATOM_NAMES_PER_RESD[RESD_MAP_1TO3[resd_name_1c]]
            n_atoms = len(atom_names)
            idxs_vec = torch.tensor([ATOM_TYPES.index(x) for x in atom_names], dtype=torch.int64)
            cord_tns_at14[idx_resd][:n_atoms] = torch.index_select(cord_tns[idx_resd], 0, idxs_vec)
            cmsk_mat_at14[idx_resd][:n_atoms] = torch.index_select(cmsk_mat[idx_resd], 0, idxs_vec)

        # pack all the data into a dict
        chain_data = {'seq': aa_seq, 'cord': cord_tns_at14, 'cmsk': cmsk_mat_at14}

        return chain_data

    @staticmethod
    def get_interfaces(prot_data: Mapping[str, Any], cutoff: float = 5.0) -> Sequence[Tuple[str, str]]:
        """Find interfaces between chains based on heavy atom distance.
        
        Args:
            prot_data: Dictionary containing protein data (seq, cord, cmsk) for each chain.
            cutoff: Distance threshold in Angstroms (default: 5.0).
            
        Returns:
            List of tuples (chain_id_1, chain_id_2) representing interacting chains.
        """
        chain_ids = sorted(list(prot_data.keys()))
        interfaces = []
        
        # Pre-extract valid coordinates to numpy arrays
        chain_coords = {}
        for cid in chain_ids:
            # prot_data[cid]['cord'] is (L, 14, 3) tensor
            # prot_data[cid]['cmsk'] is (L, 14) tensor
            cord = prot_data[cid]['cord']
            mask = prot_data[cid]['cmsk']
            
            # Convert to numpy if tensor
            if isinstance(cord, torch.Tensor):
                cord = cord.numpy()
            if isinstance(mask, torch.Tensor):
                mask = mask.numpy()
                
            # Get valid atoms (mask == 1)
            # Note: cmsk is int8, 1 means present
            valid_indices = np.where(mask == 1)
            # valid_indices is tuple (res_idx, atom_idx)
            # We need to index cord
            coords = cord[valid_indices] # (N_valid_atoms, 3)
            
            if coords.shape[0] > 0:
                chain_coords[cid] = coords

        # Check pairs
        valid_chains = sorted(list(chain_coords.keys()))
        for i in range(len(valid_chains)):
            for j in range(i + 1, len(valid_chains)):
                cid1 = valid_chains[i]
                cid2 = valid_chains[j]
                
                coords1 = chain_coords[cid1]
                coords2 = chain_coords[cid2]
                
                # Bounding box check
                min1 = coords1.min(axis=0)
                max1 = coords1.max(axis=0)
                min2 = coords2.min(axis=0)
                max2 = coords2.max(axis=0)
                
                if np.any(min1 > max2 + cutoff) or np.any(min2 > max1 + cutoff):
                    continue
                
                # Distance check
                # Use chunking to avoid memory issues
                is_contact = False
                chunk_size = 100
                
                # We can iterate over the smaller chain to minimize outer loop iterations
                if coords1.shape[0] > coords2.shape[0]:
                    c_outer, c_inner = coords2, coords1
                else:
                    c_outer, c_inner = coords1, coords2
                    
                for k in range(0, c_outer.shape[0], chunk_size):
                    chunk = c_outer[k:k+chunk_size] # (B, 3)
                    # (B, 1, 3) - (1, M, 3) -> (B, M, 3)
                    dists_sq = np.sum((chunk[:, None, :] - c_inner[None, :, :]) ** 2, axis=-1)
                    if np.any(dists_sq < cutoff**2):
                        is_contact = True
                        break
                
                if is_contact:
                    interfaces.append((cid1, cid2))
                    
        return interfaces
