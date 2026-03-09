#!/usr/bin/env bash

cd /aceph/program/ProteinAE-Multimer-v1
echo "Work path " $(pwd)
export PYTHONPATH=/aceph/program/ProteinAE-Multimer-v1:$PYTHONPATH


# export DATA_PATH="/aceph/dataset/PDB_database/processed_pdb_5A"
export DATA_PATH="/pdb_data/preprocessed_pdb" # SSH Docker

# training
# Train with preprocess
python proteinfoundation/train_ae.py --config_name preprocess_ae_pdb_monomer.yaml --preprocess --single --show_prog_bar > $DATA_PATH/pdb_monomer_40_preprocess.log
