#!/usr/bin/env bash

cd /aceph/program/ProteinAE-Multimer-v1
echo "Work path " $(pwd)
export PYTHONPATH=/aceph/program/ProteinAE-Multimer-v1:$PYTHONPATH


# export DATA_PATH="/aceph/dataset/PDB_database/processed_pdb_5A"
export DATA_PATH="/pdb_data/processed_pdb_260228" # SSH Docker

# log time cost
start_time=$(date +%s)

# Train with preprocess
echo "Preprocessing dimer ..."
python proteinfoundation/train_ae.py --config_name preprocess_ae_pdb_dimer.yaml --preprocess --single --show_prog_bar > $DATA_PATH/pdb_dimer_40_preprocess.log

echo "Preprocessing monomer ..."
python proteinfoundation/train_ae.py --config_name preprocess_ae_pdb_monomer.yaml --preprocess --single --show_prog_bar > $DATA_PATH/pdb_monomer_40_preprocess.log

echo "Done."
# log time cost
end_time=$(date +%s)
cost_time=$((end_time - start_time))
hours=$((cost_time / 3600))
echo "Time: ${hours} hours"