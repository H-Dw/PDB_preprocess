"""Unit-tests for the <DockQAssessor> class."""

import logging

from tfold.utils import tfold_init
from tfold.tools import DockQAssessor


def main():
    """Main entry."""
    # data_dir
    data_dir = '/apdcephfs_qy3/share_301997302/fandiwu/Datasets/Antigen-Benchmark'

    # configurations
    pdb_fpath_natv1 = f'{data_dir}/SAbDab-22H1-Cp/pdb.files.native/8dce_H_H_A.pdb'
    pdb_fpath_decy1 = f'{data_dir}/SAbDab-22H1-Cp/results/pdb.files.decoy.alphafold/8dce_H_H_A.pdb'

    pdb_fpath_natv2 = f'{data_dir}/SAbDab-22H1-Cp/pdb.files.native/7z1c_F_NA_A.pdb'
    pdb_fpath_decy2 = f'{data_dir}/SAbDab-22H1-Cp/results/pdb.files.decoy.alphafold/7z1c_F_NA_A.pdb'

    # initialization
    tfold_init(verb_levl='DEBUG')
    assessor = DockQAssessor()
    metric_names = assessor.metric_names

    # evaluate the decoy PDB file
    metrics = assessor.run(pdb_fpath_natv1, pdb_fpath_decy1, receptor_chains=['H', 'L'], ligand_chains=['A'])
    for metric_name in metric_names:
        logging.info('%s: %.3f', metric_name, metrics[metric_name])

    metrics = assessor.run(pdb_fpath_natv2, pdb_fpath_decy2, receptor_chains=['A'], ligand_chains=['H'])
    for metric_name in metric_names:
        logging.info('%s: %.3f', metric_name, metrics[metric_name])


if __name__ == "__main__":
    main()
