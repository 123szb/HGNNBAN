
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import argparse
import warnings
import os
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, RobertaModel
import esm
from models import HGNNBAN
from utils import set_seed, graph_collate_func, mkdir
from dataloader import DTIDataset, MultiDataLoader
from configs import get_cfg_defaults
from domain_adaptator import Discriminator
from trainer_pred import Trainer
from hypergraph_constructor import preprocess_molecule
from rdkit import Chem

# Set up argument parser
parser = argparse.ArgumentParser(description="Load train, val, test datasets and additional parameters.")
parser.add_argument("--test_path", type=str, required=True, help="Path to the test dataset.")
parser.add_argument("--trained_model", type=str, required=True, help='path to the saved model.pth')
parser.add_argument("--save_dir", type=str, required=True, help='path to save the csv of prediction probabilities')
args = parser.parse_args()

# Read test dataset
df_test = pd.read_csv(args.test_path)
df_test['Protein'] = df_test['Protein'].apply(lambda x: x[:1022] if len(x) > 1022 else x)

def canonicalize_for_chemberta(smiles):
    mol = preprocess_molecule(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")
    return Chem.MolToSmiles(mol)

df_test['_canonical_smiles'] = df_test['SMILES'].map(canonicalize_for_chemberta)
print('shape of your dataset:', df_test.shape)

# Setup the device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load ESM model for protein embeddings
esm_model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
esm_model = esm_model.eval().to(device)
batch_converter = alphabet.get_batch_converter()

# Function to get protein features
def Get_Protein_Feature(p_list):
    data_tmp = [(f"protein{i}", p[:1022]) for i, p in enumerate(p_list)]
    dictionary = {}
    for i in range((len(data_tmp) + 4) // 5):  # Process in chunks of 5
        data_part = data_tmp[i * 5:(i + 1) * 5]
        _, _, batch_tokens = batch_converter(data_part)
        batch_tokens = batch_tokens.to(device)
        with torch.no_grad():
            results = esm_model(batch_tokens, repr_layers=[33], return_contacts=False)
        token_representations = results["representations"][33]
        for j, (_, seq) in enumerate(data_part):
            emb_rep = token_representations[j, 1:len(seq) + 1].mean(0).cpu().numpy()
            dictionary[seq] = emb_rep
    return pd.DataFrame(dictionary.items(), columns=['Protein', 'esm'])

# Merge ESM features
pro_list_test = df_test['Protein'].unique()
df_test = pd.merge(df_test, Get_Protein_Feature(list(pro_list_test)), on='Protein', how='left')

# Load a pretrained ChemBERTa model and tokenizer for SMILES embeddings
model_name = "DeepChem/ChemBERTa-77M-MTR"
model_chem = RobertaModel.from_pretrained(
    model_name, num_labels=2, add_pooling_layer=True
).eval().to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Function to get ChemBERTa embeddings
def get_embeddings(df):
    emb_list = []
    for index, row in tqdm(df.iterrows(), total=df.shape[0], leave=False):
        encodings = tokenizer(row['_canonical_smiles'], return_tensors='pt', padding="max_length", max_length=130, truncation=True).to(device)
        with torch.no_grad():
            output = model_chem(**encodings)
            smiles_embeddings = output.last_hidden_state[0, 0].cpu().numpy()
            emb_list.append(smiles_embeddings)
    return emb_list

# Merge SMILES features and remove duplicate rows
df_test_unique = df_test.drop_duplicates(subset='_canonical_smiles')
emb_list_test = get_embeddings(df_test_unique)
df_test_unique['fcfp'] = emb_list_test
df_test = pd.merge(
    df_test,
    df_test_unique[['_canonical_smiles', 'fcfp']],
    on='_canonical_smiles',
    how='left',
    validate='many_to_one',
)

# Configurations and model setup
cfg = get_cfg_defaults()
cfg.merge_from_file(str(Path(__file__).with_name("HGNNBAN_DA.yaml")))
mkdir(cfg.RESULT.OUTPUT_DIR)
cfg.freeze()

# Set up the DataLoader
test_dataset = DTIDataset(df_test.index.values, df_test,cfg)
test_generator = DataLoader(test_dataset, batch_size=cfg.SOLVER.BATCH_SIZE, shuffle=False, num_workers=cfg.SOLVER.NUM_WORKERS, drop_last=False, collate_fn=graph_collate_func)

# Load HGNNBAN model and optimizer
hgnnban_model = HGNNBAN(**cfg).to(device)
opt = torch.optim.Adam(hgnnban_model.parameters(), lr=cfg.SOLVER.LR)

# Load trained model and train
hgnnban_model.load_state_dict(torch.load(args.trained_model))
trainer = Trainer(hgnnban_model, opt, device, test_generator, **cfg)
result, cm1, pred = trainer.train()

# Save results
df_test['pred'] = pred
df_test.drop(columns=['_canonical_smiles'], inplace=True)
df_test.to_csv('' + args.save_dir, index=False)

print("\nThe prediction probabilities saved in " + args.save_dir + '\n')
print("The prediction scores saved in "+"test_hyper_markdowntable_of_prediction_with_trained_model.txt")
