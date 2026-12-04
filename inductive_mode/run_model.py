import torch.nn as nn  # Neural network modules
import argparse  # Command-line argument parsing
import torch  # PyTorch deep learning framework
import esm  # Pretrained protein sequence models
import pandas as pd  # Data processing library
import numpy as np  # Numerical computing library
from torch.utils.data import DataLoader  # Data loader
import torch.nn.functional as F  # Neural network functions
from tqdm.auto import tqdm  # Progress bar
from models import HGNNBAN  # Project HGNNBAN model
from time import time  # Timing utility
from utils import set_seed, graph_collate_func, mkdir  # Project utility functions
from configs import load_run_config  # Configuration loader
from dataloader import DTIDataset, MultiDataLoader, SourceOnlyDataLoader  # Project data loaders
from trainer import Trainer  # Project trainer
from domain_adaptator import Discriminator  # Domain discriminator
from hypergraph_constructor import preprocess_molecule
from rdkit import Chem
import warnings, os  # Warning and operating system utilities
from rdkit.Chem import AllChem  # Molecular chemistry tools
import math  # Mathematical functions
from dgllife.model.gnn import GCN  # Graph convolutional network
from torch.nn.utils.weight_norm import weight_norm  # Weight normalization
import os
import warnings
import random
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

warnings.filterwarnings("ignore", category=UserWarning, module="torch._utils")

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Load train, val, test datasets and additional parameters.")


    parser.add_argument("--train_path", type=str, required=True, help="Path to the train dataset.")
    parser.add_argument("--val_path", type=str, required=True, help="Path to the validation dataset.")
    parser.add_argument("--test_path", type=str, required=True, help="Path to the test dataset.")
    parser.add_argument("--seed", type=int, required=True, help="Seed number for random processes.")
    parser.add_argument("--mode", type=str, choices=['inductive', 'transductive'], required=True, help="Mode of operation: 'inductive' or 'transductive'.")
    parser.add_argument("--output_path", type=str, default=None, help="Override OUTPUT_DIR from config file")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML overrides for HGNNBAN_DA.yaml")


    args = parser.parse_args()
    cfg, cfg_path = load_run_config(args.mode, args.seed, args.config, args.output_path)


    df_train = pd.read_csv(args.train_path)
    df_val = pd.read_csv(args.val_path)
    df_test = pd.read_csv(args.test_path)


    print(df_train.shape)
    print(df_val.shape)
    print(df_test.shape)
    print("Seed: ", args.seed)
    print("Mode: ", args.mode)

    print("\n" + "=" * 60)
    print("过滤包含'.'的混合物SMILES...")
    print("=" * 60)
    train_before = df_train.shape[0]
    val_before = df_val.shape[0]
    test_before = df_test.shape[0]

    df_train = df_train[~df_train['SMILES'].str.contains('\.', regex=False)].copy()
    df_val = df_val[~df_val['SMILES'].str.contains('\.', regex=False)].copy()
    df_test = df_test[~df_test['SMILES'].str.contains('\.', regex=False)].copy()

    print(f"训练集: {train_before} -> {df_train.shape[0]} (移除 {train_before - df_train.shape[0]} 条)")
    print(f"验证集: {val_before} -> {df_val.shape[0]} (移除 {val_before - df_val.shape[0]} 条)")
    print(f"测试集: {test_before} -> {df_test.shape[0]} (移除 {test_before - df_test.shape[0]} 条)")
    print("=" * 60 + "\n")


    df_test['Protein'] = df_test['Protein'].apply(lambda x: x[:1022] if len(x) > 1022 else x)
    df_train['Protein'] = df_train['Protein'].apply(lambda x: x[:1022] if len(x) > 1022 else x)
    df_val['Protein'] = df_val['Protein'].apply(lambda x: x[:1022] if len(x) > 1022 else x)


    def canonicalize_for_cache(smiles):
        mol = preprocess_molecule(smiles)
        if mol is None:
            raise ValueError(f"Failed to parse SMILES while building cache: {smiles}")
        return Chem.MolToSmiles(mol)

    for frame in (df_train, df_val, df_test):
        frame['_canonical_smiles'] = frame['SMILES'].map(canonicalize_for_cache)


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if cfg.FUSION.USE:
        import hashlib
        data_key = hashlib.md5(
            f"{args.train_path}|{args.val_path}|{args.test_path}".encode()
        ).hexdigest()[:12]
        cache_dir = os.path.join(os.path.dirname(args.train_path), '.feature_cache', data_key)
        os.makedirs(cache_dir, exist_ok=True)
    
        ESM_CACHE = os.path.join(cache_dir, 'esm_cache.parquet')
    
        CHEMBERTA_CACHE = os.path.join(cache_dir, 'chemberta_canonical_eval_cache.parquet')
    
        all_proteins = set(df_train['Protein'].unique()) | set(df_val['Protein'].unique()) | set(df_test['Protein'].unique())
        all_proteins = {p[:1022] for p in all_proteins}
    
        if os.path.exists(ESM_CACHE):
            esm_cache_df = pd.read_parquet(ESM_CACHE)
            cached_proteins = set(esm_cache_df['Protein'].tolist())
            print(f'ESM cache found: {len(cached_proteins)} proteins')
        else:
            esm_cache_df = pd.DataFrame(columns=['Protein', 'esm'])
            cached_proteins = set()
    
        new_proteins = all_proteins - cached_proteins
        if new_proteins:
            print(f'Extracting ESM for {len(new_proteins)} new proteins...')
            esm_model_name = "esm1b_t33_650M_UR50S"
            esm_model, alphabet = esm.pretrained.load_model_and_alphabet(esm_model_name)
            batch_converter = alphabet.get_batch_converter()
            esm_model = esm_model.eval().to(device)
    
            new_list = list(new_proteins)
            dictionary = {}
            data_tmp = [(f"protein{i}", p[:1022]) for i, p in enumerate(new_list)]
    
            for i in range(0, len(data_tmp), 5):
                data_part = data_tmp[i:i + 5]
                _, _, batch_tokens = batch_converter(data_part)
                batch_tokens = batch_tokens.to(device)
                with torch.no_grad():
                    results = esm_model(batch_tokens, repr_layers=[33], return_contacts=False)
                token_representations = results["representations"][33]
                for j, (_, seq) in enumerate(data_part):
                    emb_rep = token_representations[j, 1:len(seq) + 1].mean(0).cpu().numpy()
                    dictionary[seq] = emb_rep
    
            new_esm_df = pd.DataFrame(dictionary.items(), columns=['Protein', 'esm'])
            esm_cache_df = pd.concat([esm_cache_df, new_esm_df], ignore_index=True)
            esm_cache_df.to_parquet(ESM_CACHE, index=False)
            print(f'ESM cache updated: {len(esm_cache_df)} proteins total')
        else:
            print('All ESM features loaded from cache.')
    
        df_train = pd.merge(df_train, esm_cache_df, on='Protein', how='left')
        df_val = pd.merge(df_val, esm_cache_df, on='Protein', how='left')
        df_test = pd.merge(df_test, esm_cache_df, on='Protein', how='left')
        print('ESM feature extraction: pass\n')
    
        all_smiles = (set(df_train['_canonical_smiles'].unique()) |
                      set(df_val['_canonical_smiles'].unique()) |
                      set(df_test['_canonical_smiles'].unique()))
    
        if os.path.exists(CHEMBERTA_CACHE):
            chemberta_cache_df = pd.read_parquet(CHEMBERTA_CACHE)
            cached_smiles = set(chemberta_cache_df['canonical_smiles'].tolist())
            print(f'ChemBERTa cache found: {len(cached_smiles)} SMILES')
        else:
            chemberta_cache_df = pd.DataFrame(columns=['canonical_smiles', 'fcfp'])
            cached_smiles = set()
    
        new_smiles = all_smiles - cached_smiles
        if new_smiles:
            print(f'Extracting ChemBERTa for {len(new_smiles)} new SMILES...')
            from transformers import AutoTokenizer, RobertaModel
            chem_model = RobertaModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR", num_labels=2, add_pooling_layer=True)
            tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR")
            chem_model = chem_model.eval().to(device)
    
            new_smiles_list = list(new_smiles)
            emblist = []
            for smi in tqdm(new_smiles_list, leave=False):
                encodings = tokenizer(smi, return_tensors='pt', padding="max_length", max_length=130, truncation=True)
                encodings = encodings.to(device)
                with torch.no_grad():
                    output = chem_model(**encodings)
                    emb = output.last_hidden_state[0, 0, :].cpu().numpy().astype(np.float64)
                    emblist.append(emb)
    
            new_chem_df = pd.DataFrame({'canonical_smiles': new_smiles_list, 'fcfp': emblist})
            chemberta_cache_df = pd.concat([chemberta_cache_df, new_chem_df], ignore_index=True)
            chemberta_cache_df.to_parquet(CHEMBERTA_CACHE, index=False)
            print(f'ChemBERTa cache updated: {len(chemberta_cache_df)} SMILES total')
        else:
            print('All ChemBERTa features loaded from cache.')
    
        df_train = pd.merge(df_train, chemberta_cache_df,
                            left_on='_canonical_smiles', right_on='canonical_smiles',
                            how='left', validate='many_to_one')
        df_val = pd.merge(df_val, chemberta_cache_df,
                          left_on='_canonical_smiles', right_on='canonical_smiles',
                          how='left', validate='many_to_one')
        df_test = pd.merge(df_test, chemberta_cache_df,
                           left_on='_canonical_smiles', right_on='canonical_smiles',
                           how='left', validate='many_to_one')
        print('ChemBERTa feature extraction: pass\n')
    else:
        # Preserve the existing batch/input format; FF-disabled models ignore these placeholders.
        df_train, df_val, df_test = (frame.reset_index(drop=True) for frame in (df_train, df_val, df_test))
        for frame in (df_train, df_val, df_test):
            frame['fcfp'] = [np.zeros(384, dtype=np.float64) for _ in range(len(frame))]
            frame['esm'] = [np.zeros(1280, dtype=np.float64) for _ in range(len(frame))]
        print('FF disabled: skipping ChemBERTa/ESM feature extraction and fusion.\n')

    torch.cuda.empty_cache()
    warnings.filterwarnings("ignore")
    set_seed(args.seed)
    mkdir(cfg.RESULT.OUTPUT_DIR)
    experiment = None
    print(f"Config yaml: {cfg_path}")
    if args.config:
        print(f"Config overrides: {args.config}")
    print(f"Modules: FF={cfg.FUSION.USE}, BAN={cfg.BCN.USE}, CDAN={cfg.DA.USE}")
    print(f"Drug encoder: {'HGCN' if cfg.DRUG.USE_HYPERGRAPH else 'GCN'}")
    print(f"Solver: LR={cfg.SOLVER.LR:g}, DA_LR={cfg.SOLVER.DA_LR:g}, "
          f"batch_size={cfg.SOLVER.BATCH_SIZE}, epochs={cfg.SOLVER.MAX_EPOCH}, "
          f"label_smoothing={cfg.SOLVER.LABEL_SMOOTHING:g}")
    print(f"Output directory: {cfg.RESULT.OUTPUT_DIR}")
    print(f"Running on: {device}")
    print(f"Hyperparameters:")
    print(dict(cfg))

    train_dataset = DTIDataset(df_train.index.values, df_train, cfg)
    val_dataset = DTIDataset(df_val.index.values, df_val, cfg)
    test_dataset = DTIDataset(df_test.index.values, df_test, cfg)

    def seed_worker(worker_id):
        np.random.seed(args.seed + worker_id)
        random.seed(args.seed + worker_id)

    params1 = {'batch_size': cfg.SOLVER.BATCH_SIZE, 'shuffle': True, 'num_workers': cfg.SOLVER.NUM_WORKERS,
               'drop_last': True, 'collate_fn': graph_collate_func, 'worker_init_fn': seed_worker}
    params2 = {'batch_size': cfg.SOLVER.BATCH_SIZE, 'shuffle': True, 'num_workers': cfg.SOLVER.NUM_WORKERS,
               'drop_last': True, 'collate_fn': graph_collate_func, 'worker_init_fn': seed_worker}
    source_generator = DataLoader(train_dataset, **params2)
    target_generator = DataLoader(val_dataset, **params1)
    n_batches = max(len(source_generator), len(target_generator))
    multi_generator = (
        MultiDataLoader(dataloaders=[source_generator, target_generator], n_batches=n_batches)
        if cfg.DA.USE else None
    )
    if not cfg.DA.USE and args.mode == 'inductive':
        training_generator = SourceOnlyDataLoader(source_generator, n_batches)
    else:
        training_generator = DataLoader(train_dataset, **params2)
    params1['shuffle'] = False
    params1['drop_last'] = False
    if args.mode == 'inductive':
        val_generator = DataLoader(test_dataset,**params1)
    else:
        val_generator = DataLoader(val_dataset,**params1)

    test_generator = DataLoader(test_dataset,**params1)

    hgnnban_model = HGNNBAN(**cfg).to(device)

    chemberta_lr = cfg.SOLVER.get("CHEMBERTA_LR", 5e-6)
    chemberta_params = (
        list(hgnnban_model.molecule_FCFP.chemberta.parameters())
        if hgnnban_model.use_ff else []
    )
    other_params = [p for n, p in hgnnban_model.named_parameters() if 'chemberta' not in n]
    if chemberta_lr > 0 and chemberta_params:
        opt = torch.optim.Adam([
            {'params': other_params, 'lr': cfg.SOLVER.LR},
            {'params': chemberta_params, 'lr': chemberta_lr},
        ])
    else:
        for p in chemberta_params:
            p.requires_grad = False
        opt = torch.optim.Adam(other_params, lr=cfg.SOLVER.LR)

    if cfg.DA.USE:
            if cfg["DA"]["RANDOM_LAYER"]:
                domain_dmm = Discriminator(input_size=cfg["DA"]["RANDOM_DIM"], n_class=cfg["DECODER"]["BINARY"]).to(device)
            else:
                domain_dmm = Discriminator(input_size=cfg["DECODER"]["IN_DIM"] * cfg["DECODER"]["BINARY"],
                                           n_class=cfg["DECODER"]["BINARY"]).to(device)
            opt = torch.optim.Adam(hgnnban_model.parameters(), lr=cfg.SOLVER.LR)
            opt_da = torch.optim.Adam(domain_dmm.parameters(), lr=cfg.SOLVER.DA_LR)
    else:
            opt = torch.optim.Adam(hgnnban_model.parameters(), lr=cfg.SOLVER.LR)



    if not cfg.DA.USE:
        trainer = Trainer(hgnnban_model, opt, device, training_generator, val_generator, test_generator, opt_da=None,
                              discriminator=None,
                              experiment=experiment, **cfg)
    else:
        trainer = Trainer(hgnnban_model, opt, device, multi_generator, val_generator, test_generator, opt_da=opt_da,
                             discriminator=domain_dmm,
                             experiment=None, **cfg)


    result = trainer.train()
    print('pass')
