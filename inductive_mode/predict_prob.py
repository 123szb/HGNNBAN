import torch
import numpy as np
import pandas as pd
import argparse
import os
from pathlib import Path
import dgl
from functools import partial
from torch.utils.data import DataLoader
from dgllife.utils import mol_to_bigraph, CanonicalAtomFeaturizer, CanonicalBondFeaturizer
from rdkit import Chem
import esm

from models import HGNNBAN
from utils import integer_label_protein
from hypergraph_constructor import build_molecular_hypergraph, preprocess_molecule
from configs import get_cfg_defaults


class UnlabeledDataset(torch.utils.data.Dataset):


    def __init__(self, list_IDs, df, config, max_drug_nodes=130):
        self.list_IDs = list_IDs
        self.df = df
        self.max_drug_nodes = max_drug_nodes
        self.config = config
        self.atom_featurizer = CanonicalAtomFeaturizer()
        self.bond_featurizer = CanonicalBondFeaturizer(self_loop=True)
        # Preserve the RDKit mol atom order so DGL nodes and hyperedges share
        # exactly the same atom indices.
        self.fc = partial(
            mol_to_bigraph,
            add_self_loop=True,
            canonical_atom_order=False,
        )

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        index = self.list_IDs[index]
        smiles = self.df.iloc[index]['SMILES']

        mol = preprocess_molecule(smiles)
        if mol is None:
            raise ValueError(f"Failed to parse SMILES: {smiles}")
        preprocessed_smiles = Chem.MolToSmiles(mol)
        num_atoms = mol.GetNumAtoms()

        v_d = self.fc(mol=mol,
                      node_featurizer=self.atom_featurizer,
                      edge_featurizer=self.bond_featurizer)
        actual_node_feats = v_d.ndata.pop('h')
        num_actual_nodes = actual_node_feats.shape[0]
        if num_actual_nodes > self.max_drug_nodes:
            raise ValueError(
                f"Molecule has {num_actual_nodes} atoms, exceeding "
                f"DRUG.MAX_NODES={self.max_drug_nodes}: {preprocessed_smiles}"
            )
        virtual_node_bit = torch.zeros([num_actual_nodes, 1])
        actual_node_feats = torch.cat((actual_node_feats, virtual_node_bit), 1)
        v_d.ndata['h'] = actual_node_feats

        cyclic_hyperedges, functional_group_hyperedges, specific_atom_hyperedges, \
            cyclic_bond_feats, func_bond_feats, spec_bond_feats = build_molecular_hypergraph(
                mol, self.config, self.max_drug_nodes)

        seen = set()
        clean_edges = []
        hyperedge_types = []
        bond_feats_list = []

        def _add_edges(edges, etype, bfeats):
            for edge, bf in zip(edges, bfeats):
                edge = list(set(edge))
                edge = [v for v in edge if isinstance(v, int)]
                edge = [v for v in edge if 0 <= v < num_actual_nodes]
                if len(edge) >= 2:
                    key = frozenset(edge)
                    if key not in seen:
                        seen.add(key)
                        clean_edges.append(edge)
                        hyperedge_types.append(etype)
                        bond_feats_list.append(bf)

        _add_edges(cyclic_hyperedges, 0, cyclic_bond_feats)
        _add_edges(functional_group_hyperedges, 1, func_bond_feats)
        _add_edges(specific_atom_hyperedges, 2, spec_bond_feats)

        v_p = integer_label_protein(self.df.iloc[index]['Protein'])
        esm = self.df.iloc[index]['esm']

        return v_d, preprocessed_smiles, v_p, esm, clean_edges, hyperedge_types, bond_feats_list


def collate(x):
    d_list, preprocessed_smiles_list, v_p, esm, hyperedges_list, hyperedge_types, bond_feats_list = zip(*x)
    node_counts = [g.num_nodes() for g in d_list]
    offsets = []
    total = 0
    for n in node_counts:
        offsets.append(total)
        total += n

    batch_hyperedges = []
    batch_hyperedge_types = []
    batch_bond_feats = []
    for i, edges in enumerate(hyperedges_list):
        offset = offsets[i]
        types_i = hyperedge_types[i]
        bf_i = bond_feats_list[i]
        for j, edge in enumerate(edges):
            if not isinstance(edge, (list, tuple)):
                continue
            new_edge = [v + offset for v in edge if isinstance(v, int)]
            if len(new_edge) >= 2:
                batch_hyperedges.append(new_edge)
                batch_hyperedge_types.append(types_i[j])
                batch_bond_feats.append(bf_i[j])

    d = dgl.batch(d_list)
    return (d, preprocessed_smiles_list,
            torch.tensor(np.array(v_p)),
            torch.tensor(np.array(esm)),
            batch_hyperedges, batch_hyperedge_types,
            torch.tensor(np.array(batch_bond_feats), dtype=torch.float32))


parser = argparse.ArgumentParser(description="Predict binding probability for unlabeled data.")
parser.add_argument("--test_path", type=str, required=True,
                    help="Path to the unlabeled dataset (CSV with SMILES and Protein columns only).")
parser.add_argument("--trained_model", type=str, required=True, help="Path to the saved model.pth.")
parser.add_argument("--save_dir", type=str, required=True, help="Path to save the CSV of prediction probabilities.")
args = parser.parse_args()

# Read unlabeled data using the SMILES and Protein columns.
df_test = pd.read_csv(args.test_path)
df_test['Protein'] = df_test['Protein'].apply(lambda x: x[:1022] if len(x) > 1022 else x)
print('shape of your dataset:', df_test.shape)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

esm_model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
esm_model = esm_model.eval().to(device)
batch_converter = alphabet.get_batch_converter()


def Get_Protein_Feature(p_list):
    data_tmp = [(f"protein{i}", p[:1022]) for i, p in enumerate(p_list)]
    dictionary = {}
    for i in range((len(data_tmp) + 4) // 5):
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


pro_list_test = df_test['Protein'].unique()
df_test = pd.merge(df_test, Get_Protein_Feature(list(pro_list_test)), on='Protein', how='left')

cfg = get_cfg_defaults()
cfg.merge_from_file(str(Path(__file__).with_name("HGNNBAN_DA.yaml")))
cfg.freeze()

test_dataset = UnlabeledDataset(df_test.index.values, df_test, cfg)
test_generator = DataLoader(test_dataset, batch_size=cfg.SOLVER.BATCH_SIZE, shuffle=False,
                            num_workers=cfg.SOLVER.NUM_WORKERS, drop_last=False, collate_fn=collate)

hgnnban_model = HGNNBAN(**cfg).to(device)
hgnnban_model.load_state_dict(torch.load(args.trained_model, map_location=device))
hgnnban_model.eval()

pred_probs = []
with torch.no_grad():
    for (v_d, preprocessed_smiles, v_p, esm, hyperedges_list, hyperedge_types, bond_feats) in test_generator:
        esm = torch.tensor(esm, dtype=torch.float32).reshape(esm.shape[0], 1, 1280)
        v_d = v_d.to(device)
        v_p = v_p.to(device)
        esm = esm.to(device)

        _, _, _, score = hgnnban_model(
            v_d,
            preprocessed_smiles,
            v_p,
            esm,
            hyperedges_list,
            hyperedge_types,
            device,
        )

        prob = torch.softmax(score, dim=1)[:, 1]
        pred_probs.extend(prob.cpu().tolist())

df_test['pred'] = pred_probs


df_test = df_test.sort_values('pred', ascending=False).reset_index(drop=True)

save_dir = os.path.dirname(os.path.abspath(args.save_dir))
if save_dir:
    os.makedirs(save_dir, exist_ok=True)
df_test.to_csv(args.save_dir, index=False)

print("\nThe prediction probabilities saved in " + args.save_dir)
