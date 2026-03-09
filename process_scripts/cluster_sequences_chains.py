import pandas as pd
import os, sys
import argparse
import pathlib
import shutil
import subprocess

# def df_to_fasta(df_interfaces, fasta_file):
#     with open(fasta_file, 'w') as f:
#         for _, row in df_interfaces.iterrows():
#             sequence = row['sequences'].replace(",", "")    # Different chains splited by ','
#             # f.write(f">{row['pdb']}_{row['interface_chain']}\n{sequence}\n")
#             f.write(f">{row['pdb']}\n{sequence}\n")

def df_to_fasta(df_interfaces, fasta_file):
    with open(fasta_file, 'w') as f:
        for _, row in df_interfaces.iterrows():
            chain_ids = row['pdb'].split('_')[1:-1]
            chain_sequences = row['sequences'].split(',')    # Different chains splited by ','
            for chain_id, chain_sequence in zip(chain_ids, chain_sequences):
                f.write(f">{row['pdb']}_{chain_id}\n{chain_sequence}\n")

def cluster(
    fasta_file:str, 
    cluster_output_filepath: str = None,
    min_seq_id: float = 0.5,
    coverage: float = 0.8,
    silence_mmseqs_output: bool = False,
    efficient_linclust: bool = False,
):
    if cluster_output_filepath is None:
        cluster_output_filepath = f"cluster_rep_seq_id_{min_seq_id}_c_{coverage}.fasta"

    cluster_fasta_path = pathlib.Path(cluster_output_filepath)
    cluster_tsv_path = cluster_fasta_path.with_suffix(".tsv")

    # Run MMseqs2 clustering
    if shutil.which("mmseqs") is None:
        print("MMseqs2 not found. Please install it: conda install -c conda-forge -c bioconda mmseqs2")
        return

    if efficient_linclust:
        # Use efficient linclust algorithm that scales linearly with input size
        cmd = f"mmseqs easy-linclust {fasta_file} pdb_cluster tmp --min-seq-id {min_seq_id} -c {coverage} --cov-mode 1"
    else:
        # Use standard cascaded clustering algorithm
        cmd = f"mmseqs easy-cluster {fasta_file} pdb_cluster tmp --min-seq-id {min_seq_id} -c {coverage} --cov-mode 1"
        
    if silence_mmseqs_output:
        subprocess.run(cmd.split(), stdout=subprocess.DEVNULL)
    else:
        subprocess.run(cmd.split())
        
    # Rename output files
    shutil.move("pdb_cluster_rep_seq.fasta", cluster_fasta_path)
    shutil.move("pdb_cluster_cluster.tsv", cluster_tsv_path)

def fasta_to_df(fasta_input_file: str) -> pd.DataFrame:
    """
    Convert a FASTA file to a pandas DataFrame.

    Args:
        fasta_input_file (str): Path to the input FASTA file.

    Returns:
        pd.DataFrame: DataFrame containing 'id' and 'sequence' columns.
    """
    data = []
    with open(fasta_input_file, "r") as file:
        sequence_id = None
        sequence = []
        for line in file:
            line = line.strip()
            if line.startswith(">"):
                if sequence_id is not None:
                    data.append([sequence_id, "".join(sequence)])
                sequence_id = line[1:]
                sequence = []
            else:
                sequence.append(line)
        if sequence_id is not None:
            data.append([sequence_id, "".join(sequence)])

        df = pd.DataFrame(data, columns=["id", "sequence"])
    return df

def main(interface_file, min_seq_id, coverage, efficient_linclust):
    print(f"Loading interface definitions from {interface_file}")
    df_interfaces = pd.read_csv(interface_file, sep="\t")
    print(f"Loaded {len(df_interfaces)} interface definitions")

    df_interfaces['pdb'] = df_interfaces['pair_file'].apply(lambda x: x.split('.')[0])  # Extract pdb id from filename

    fasta_file = interface_file.replace(".tsv", "_sequences.fasta")

    df_to_fasta(df_interfaces, fasta_file)

    cluster_output_filepath = os.path.join(os.path.dirname(interface_file), f"cluster_rep_seq_id_{min_seq_id}_c_{coverage}.fasta")
    
    cluster(
        fasta_file=fasta_file,
        cluster_output_filepath=cluster_output_filepath,
        min_seq_id=min_seq_id,
        coverage=coverage,
        efficient_linclust=efficient_linclust,
    )

    # Extract cluster table
    cluster_tsv_path = cluster_output_filepath.replace('.fasta', '.tsv')
    member_to_rep = {}
    with open(cluster_tsv_path, 'r') as f:
        for line in f:
            rep_id, members_str = line.strip().split('\t')
            members = members_str.split(',')
            for member in members:
                member_to_rep[member] = rep_id

    def generate_cluster_id(row):
        parts = row['pdb'].split('_')
        chain_ids = parts[1:-1]
        rep_ids = []
        for chain_id in chain_ids:
            entry_name = f"{row['pdb']}_{chain_id}"
            rep_ids.append(member_to_rep.get(entry_name, "UNK"))
        return ','.join(rep_ids)

    df_interfaces['cluster_id'] = df_interfaces.apply(generate_cluster_id, axis=1)

    # Randomly select one representative complex for each cluster
    df_dedup = df_interfaces.groupby('cluster_id').sample(n=1, random_state=42)
    print(f"Number of unique complex clusters: {len(df_dedup)}")
    
    cluster_filename = interface_file.replace(".tsv", f"_cluster{min_seq_id}_c_{coverage}.tsv")
    df_dedup.to_csv(cluster_filename, sep="\t", index=False)
    print(f"Saved {len(df_dedup)} representative complexes to {cluster_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process interface file and perform clustering.")
    parser.add_argument("interface_file", help="Path to the interface file (TSV format).")
    parser.add_argument("min_seq_id", type=float, help="Minimum sequence identity for clustering.")
    parser.add_argument("--coverage", type=float, default=0.8, help="Coverage threshold for clustering.")
    parser.add_argument("--efficient_linclust", action="store_true", help="Use efficient linclust algorithm.")
    
    args = parser.parse_args()
    
    main(args.interface_file, args.min_seq_id, args.coverage, args.efficient_linclust)
