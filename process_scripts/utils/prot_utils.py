"""Protein-related utility functions."""

import os
import gzip
from collections import OrderedDict
from collections import defaultdict

import torch
import torch.nn.functional as F

from utils.tensor_utils import batched_gather


def parse_fas_file(path):
    """Parse the FASTA file.

    Args:
    * path: path to the FASTA file (could be GZIP-compressed)

    Returns:
    * prot_id: protein ID (as in the commentary line)
    * aa_seq: amino-acid sequence
    """

    # parse all the lines in the FASTA file
    assert os.path.exists(path), f'FASTA file does not exist: {path}'
    if not path.endswith('.gz'):
        with open(path, 'r', encoding='UTF-8') as i_file:
            i_lines = [i_line.strip() for i_line in i_file]
    else:
        with gzip.open(path, 'rt') as i_file:
            i_lines = [i_line.strip() for i_line in i_file]

    # determine the protein ID & amino-acid sequence
    prot_id = i_lines[0][1:]
    aa_seq = ''.join(i_lines[1:])

    return prot_id, aa_seq


def parse_fas_file_mult(path, is_ordered=True):
    """Parse the FASTA file containing multiple chains.

    Args:
    * path: path to the FASTA file (can be GZIP-compressed)
    * is_ordered: (optional) whether the output dict is ordered as in the FASTA file

    Returns:
    * aa_seq_dict: (ordered) dict of (ID, sequence) pairs
    """

    # parse all the lines in the FASTA file
    assert os.path.exists(path), f'FASTA file does not exist: {path}'
    if not path.endswith('.gz'):
        with open(path, 'r', encoding='UTF-8') as i_file:
            i_lines = [i_line.strip() for i_line in i_file]
    else:
        with gzip.open(path, 'rt') as i_file:
            i_lines = [i_line.strip() for i_line in i_file]

    # build an ordered dict of (ID, sequence) pairs
    key_last = None
    aa_seq_dict = OrderedDict() if is_ordered else {}
    for i_line in i_lines:
        if i_line.startswith('>'):
            key_last = i_line[1:]
            aa_seq_dict[key_last] = ''
        else:
            assert key_last is not None, f'failed to get the protein ID in {path}'
            aa_seq_dict[key_last] += i_line

    return aa_seq_dict


def export_fas_file(prot_id, aa_seq, path):
    """Export the amino-acid sequence to a FASTA file.

    Args:
    * prot_id: protein ID (as in the commentary line)
    * aa_seq: amino-acid sequence
    * path: path to the FASTA file

    Returns: n/a
    """

    os.makedirs(os.path.dirname(os.path.realpath(path)), exist_ok=True)
    with open(path, 'w', encoding='UTF-8') as o_file:
        o_file.write(f'>{prot_id}\n{aa_seq}\n')


def export_fas_file_mult(aa_seq_dict, path):
    """Export amino-acid sequences of multiple chains to a FASTA file.

    Args:
    * aa_seq_dict: ordered dict of (ID, sequence) pairs
    * path: path to the FASTA file

    Returns: n/a
    """

    os.makedirs(os.path.dirname(os.path.realpath(path)), exist_ok=True)
    with open(path, 'w', encoding='UTF-8') as o_file:
        for prot_id, aa_seq in aa_seq_dict.items():
            o_file.write(f'>{prot_id}\n{aa_seq}\n')


def parse_idx_file(path):
    """Parse the plain-text file of HDF5 index (HDF5 file name -> protein IDs).

    Args:
    * path: path to the HDF5 index file

    Returns:
    * prot_dict: dict of HDF5 index (HDF5 file name -> protein IDs)
    """

    prot_dict = {}  # key: protein ID => value: HDF5 file name
    with open(path, 'r', encoding='UTF-8') as i_file:
        for i_line in i_file:
            sub_strs = i_line.split()
            hdf_fname, prot_ids = sub_strs[0], sub_strs[1:]
            prot_dict.update({x: hdf_fname for x in prot_ids})

    return prot_dict


def get_asym_ids(aa_seqs):
    """Get aymmetric IDs that distinguish between chains.

    Args:
    * aa_seqs: list of amino-acid sequences, each of length L_i

    Returns:
    * asym_ids: asymmetric IDs of size L (L = \ sum_i L_i)
    """

    asym_ids_list = []
    for idx, aa_seq in enumerate(aa_seqs):
        asym_ids_list.append(idx * torch.ones(len(aa_seq), dtype=torch.int64))
    asym_ids = torch.cat(asym_ids_list)

    return asym_ids


def get_enty_ids(aa_seqs):
    """Get entity IDs that distinguish between unique chain sequences.

    Args:
    * aa_seqs: list of amino-acid sequences, each of length L_i

    Returns:
    * enty_ids: entity IDs of size L (L = \ sum_i L_i)
    """

    enty_ids_list = []
    aa_seqs_uniq = list(set(aa_seqs))
    for aa_seq in aa_seqs:
        enty_id = aa_seqs_uniq.index(aa_seq)
        enty_ids_list.append(enty_id * torch.ones(len(aa_seq), dtype=torch.int64))
    enty_ids = torch.cat(enty_ids_list)

    return enty_ids


def get_symm_ids(aa_seqs):
    """Get symmetric IDs that distinguish between chains of the same sequence.

    Args:
    * aa_seqs: list of amino-acid sequences, each of length L_i

    Returns:
    * symm_ids: symmetric IDs of size L (L = \ sum_i L_i)
    """

    symm_ids_list = []
    symm_id_dict = defaultdict(int)
    for aa_seq in aa_seqs:
        symm_id = symm_id_dict[aa_seq]
        symm_ids_list.append(symm_id * torch.ones(len(aa_seq), dtype=torch.int64))
        symm_id_dict[aa_seq] += 1
    symm_ids = torch.cat(symm_ids_list)

    return symm_ids


def expressCoordinatesInFrame(
    coordinate: torch.Tensor, frames: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Algorithm 29 Express coordinate in frame

    Args:
        coordinate (torch.Tensor): the input coordinate
            [..., N_atom, 3]
        frames (torch.Tensor): the input frames
            [..., N_frame, 3, 3]
        eps (float): Small epsilon value

    Returns:
        torch.Tensor: the transformed coordinate projected onto frame basis
            [..., N_frame, N_atom, 3]
    """
    # Extract frame atoms
    a, b, c = torch.unbind(frames, dim=-2)  # a, b, c shape: [..., N_frame, 3]
    w1 = F.normalize(a - b, dim=-1, eps=eps)
    w2 = F.normalize(c - b, dim=-1, eps=eps)
    # Build orthonormal basis
    e1 = F.normalize(w1 + w2, dim=-1, eps=eps)
    e2 = F.normalize(w2 - w1, dim=-1, eps=eps)
    e3 = torch.cross(e1, e2, dim=-1)  # [..., N_frame, 3]
    # Project onto frame basis
    d = coordinate[..., None, :, :] - b[..., None, :]  # [..., N_frame, N_atom, 3]
    x_transformed = torch.cat(
        [
            torch.sum(d * e1[..., None, :], dim=-1, keepdim=True),
            torch.sum(d * e2[..., None, :], dim=-1, keepdim=True),
            torch.sum(d * e3[..., None, :], dim=-1, keepdim=True),
        ],
        dim=-1,
    )  # [..., N_frame, N_atom, 3]
    return x_transformed


def gather_frame_atom_by_indices(
    coordinate: torch.Tensor, frame_atom_index: torch.Tensor, dim: int = -2
) -> torch.Tensor:
    """construct frames from coordinate

    Args:
        coordinate (torch.Tensor):  the input coordinate
            [..., N_atom, 3]
        frame_atom_index (torch.Tensor): indices of three atoms in each frame
            [..., N_frame, 3] or [N_frame, 3]
        dim (torch.Tensor): along which dimension to select the frame atoms
    Returns:
        torch.Tensor: the constructed frames
            [..., N_frame, 3[three atom], 3[three coordinate]]
    """
    if len(frame_atom_index.shape) == 2:
        # the navie case
        x1 = torch.index_select(
            coordinate, dim=dim, index=frame_atom_index[:, 0]
        )  # [..., N_frame, 3]
        x2 = torch.index_select(
            coordinate, dim=dim, index=frame_atom_index[:, 1]
        )  # [..., N_frame, 3]
        x3 = torch.index_select(
            coordinate, dim=dim, index=frame_atom_index[:, 2]
        )  # [..., N_frame, 3]
        return torch.stack([x1, x2, x3], dim=dim)
    else:
        assert (
            frame_atom_index.shape[:dim] == coordinate.shape[:dim]
        ), "batch size dims should match"

    x1 = batched_gather(
        data=coordinate,
        inds=frame_atom_index[..., 0],
        dim=dim,
        no_batch_dims=len(coordinate.shape[:dim]),
    )  # [..., N_frame, 3]
    x2 = batched_gather(
        data=coordinate,
        inds=frame_atom_index[..., 1],
        dim=dim,
        no_batch_dims=len(coordinate.shape[:dim]),
    )  # [..., N_frame, 3]
    x3 = batched_gather(
        data=coordinate,
        inds=frame_atom_index[..., 2],
        dim=dim,
        no_batch_dims=len(coordinate.shape[:dim]),
    )  # [..., N_frame, 3]

    return torch.stack([x1, x2, x3], dim=dim)
