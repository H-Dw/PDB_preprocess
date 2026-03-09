"""Unit-tests for <mmCIFParser>."""

import logging

from tfold.utils import tfold_init
from tfold.utils import inspect_data
from tfold.tools import mmCIFParser


def main():
    """Main entry."""

    # configurations
    cif_fpath = '/root/example/7u8e.cif.gz'

    # initialization
    tfold_init(verb_levl='DEBUG')

    # test w/ <mmCIFParser>
    parser = mmCIFParser()
    prot_data, meta_data, error_msg = parser.load(cif_fpath)
    inspect_data(prot_data, name='prot_data')
    logging.info('meta data: %s', meta_data)
    logging.info('parsing error: %s', error_msg)

    if prot_data:
        interfaces = mmCIFParser.get_interfaces(prot_data)
        logging.info(f"Interfaces found in {cif_fpath}: {interfaces}")

    for chain_id, chain_data in prot_data.items():
        for idx_resd, resd_name in enumerate(chain_data['seq']):
            mask_str = ''.join(['*' if x == 1 else '.' for x in chain_data['cmsk'][idx_resd]])
            print(f'{idx_resd + 1:03d} {resd_name} {mask_str}')


if __name__ == '__main__':
    main()
