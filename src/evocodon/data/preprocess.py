"""Generic protein/CDS/species serializer for user-provided corpora."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from evocodon.data.sequence import normalize_cds, normalize_protein, translate_cds
from evocodon.data.species import SpeciesLibrary
from evocodon.model.tokenizer import BioTokenizer

def preprocess_table(csv_path, output_dir, species_table_path, max_src_len=1024, max_tgt_len=1024):
    frame = pd.read_csv(csv_path)
    required = {'Species', 'Protein_Sequence', 'CDS_Sequence'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing required columns: {sorted(required - set(frame.columns))}')
    tokenizer = BioTokenizer()
    library = SpeciesLibrary(species_table_path)
    rows = []
    for _, row in frame.iterrows():
        try:
            protein = normalize_protein(row['Protein_Sequence'], add_terminal_stop=True)
            cds = normalize_cds(row['CDS_Sequence'])
            translated, _ = translate_cds(cds, add_terminal_stop=True)
            if translated != protein:
                continue
            record = library._by_exact.get(str(row['Species']).strip().lower())
            if record is None:
                continue
            src = [tokenizer.BOS_ID] + tokenizer.encode_protein(protein) + [tokenizer.EOS_ID]
            tgt = [tokenizer.BOS_ID] + tokenizer.encode_cds(cds) + [tokenizer.EOS_ID]
            if len(src) <= max_src_len and len(tgt) <= max_tgt_len:
                rows.append((src, tgt, record.vector))
        except Exception:
            continue
    if not rows:
        raise ValueError('No valid rows')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    src_path, tgt_path, vec_path = output/'train_src.npy', output/'train_tgt.npy', output/'train_vec.npy'
    src_map = np.memmap(src_path, dtype='int32', mode='w+', shape=(n, max_src_len))
    tgt_map = np.memmap(tgt_path, dtype='int32', mode='w+', shape=(n, max_tgt_len))
    vec_map = np.memmap(vec_path, dtype='float32', mode='w+', shape=(n, 64))
    src_map[:] = tokenizer.PAD_ID
    tgt_map[:] = tokenizer.PAD_ID
    for index, (src, tgt, vector) in enumerate(rows):
        src_map[index, :len(src)] = src
        tgt_map[index, :len(tgt)] = tgt
        vec_map[index] = vector
    src_map.flush(); tgt_map.flush(); vec_map.flush()
    metadata = {'num_samples': n, 'max_src_len': max_src_len, 'max_tgt_len': max_tgt_len, 'src_path': str(src_path), 'tgt_path': str(tgt_path), 'vec_path': str(vec_path)}
    metadata_path = output/'dataset_meta.pt'
    torch.save(metadata, metadata_path)
    return metadata_path

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--species-table', required=True)
    args = parser.parse_args(argv)
    print(preprocess_table(args.csv, args.output_dir, args.species_table))

if __name__ == '__main__':
    main()
