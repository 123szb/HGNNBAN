import pandas as pd
import torch.utils.data as data
import torch
import numpy as np
import dgl
import copy
from functools import partial
from dgllife.utils import mol_to_bigraph, CanonicalAtomFeaturizer, CanonicalBondFeaturizer
from utils import integer_label_protein, _attach_hgcn_batch_metadata
from hypergraph_constructor import build_molecular_hypergraph
from rdkit import Chem


def _cached_pair_inputs(dataset, row, index):
    smiles = row['SMILES']
    if smiles not in dataset._molecule_cache:
        dataset._molecule_cache[smiles] = dataset._build_molecule(smiles, index)
    # Return independent objects so callers cannot contaminate the CPU cache.
    graph, processed_smiles, edges, edge_types, bond_feats = copy.deepcopy(
        dataset._molecule_cache[smiles]
    )
    sequence = row['Protein']
    if sequence not in dataset._protein_cache:
        dataset._protein_cache[sequence] = integer_label_protein(sequence)
    protein = dataset._protein_cache[sequence].copy()
    return graph, smiles, processed_smiles, protein, edges, edge_types, bond_feats


class DTIDataset(data.Dataset):

    def __init__(self, list_IDs, df, config, max_drug_nodes=130):

        self.list_IDs = list_IDs
        self.df = df
        self.max_drug_nodes = max_drug_nodes
        self.config = config
        self._molecule_cache = {}
        self._protein_cache = {}

        self.atom_featurizer = CanonicalAtomFeaturizer()
        self.bond_featurizer = CanonicalBondFeaturizer(self_loop=True)
        # Keep DGL node i aligned with RDKit mol atom i.  The default
        # canonical_atom_order=True can silently reorder graph nodes while
        # hyperedges below still use the original mol atom indices.
        self.fc = partial(
            mol_to_bigraph,
            add_self_loop=True,
            canonical_atom_order=False,
        )

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        index = self.list_IDs[index]
        row = self.df.iloc[index]
        v_d, smiles, preprocessed_smiles, v_p, hyperedges_list, hyperedge_types, bond_feats_list = \
            _cached_pair_inputs(self, row, index)
        return (
            v_d, smiles, preprocessed_smiles, row['fcfp'], v_p, row['esm'], row['Y'],
            hyperedges_list, hyperedge_types, bond_feats_list,
        )

    def _build_molecule(self, smiles, index):



        from hypergraph_constructor import preprocess_molecule
        mol = preprocess_molecule(smiles)
        if mol is None:
            raise ValueError(f"Failed to parse SMILES: {smiles}")

        preprocessed_smiles = Chem.MolToSmiles(mol)
        num_atoms = mol.GetNumAtoms()


        v_d = self.fc(
            mol=mol,
            node_featurizer=self.atom_featurizer,
            edge_featurizer=self.bond_featurizer
        )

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

        # Keep only real atoms in the graph. The selected encoder pads its output later.

        if not self.config["DRUG"].get("USE_HYPERGRAPH", True):
            return v_d, preprocessed_smiles, [], [], []

        try:
            hyperedges = build_molecular_hypergraph(
                mol,
                self.config,
                self.max_drug_nodes  # Adjust the atom limit here.
            )
        except ValueError as e:

            print("\n" + "=" * 80)
            print(f"❌ 数据加载时超图构建失败")
            print("=" * 80)
            print(f"数据索引: {index}")
            print(f"原始 SMILES: {smiles}")
            print(f"预处理后 SMILES: {preprocessed_smiles}")
            print(f"错误信息: {str(e)}")
            print(f"分子原子数: {num_atoms}")
            print(f"实际节点数: {num_actual_nodes}")
            print(f"HGCN输出补零位置数: {self.max_drug_nodes - num_actual_nodes}")
            print("=" * 80)
            raise


        cyclic_hyperedges, functional_group_hyperedges, specific_atom_hyperedges, \
        cyclic_bond_feats, func_bond_feats, spec_bond_feats = hyperedges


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

        hyperedges_list = clean_edges

        original_count = len(cyclic_hyperedges) + len(functional_group_hyperedges) + len(specific_atom_hyperedges)
        if original_count > 0 and len(hyperedges_list) == 0:
            print("\n" + "=" * 80)
            print(f"⚠️  警告：所有超边在清理后被过滤")
            print("=" * 80)
            print(f"数据索引: {index}")
            print(f"SMILES: {smiles}")
            print(f"分子原子数: {num_atoms}")
            print(f"实际节点数: {num_actual_nodes}")
            print(f"原始超边总数: {original_count}")
            print(f"  - 环超边: {len(cyclic_hyperedges)}")
            print(f"  - 官能团超边: {len(functional_group_hyperedges)}")
            print(f"  - 特定原子超边: {len(specific_atom_hyperedges)}")
            print(f"清理后超边总数: {len(hyperedges_list)}")
            print(f"被过滤原因:")
            print(f"  - 索引超出范围 [0, {num_actual_nodes})")
            print(f"  - 超边长度 < 2")
            print(f"  - 非整数索引")
            print("=" * 80)

        # =========================

        return v_d, preprocessed_smiles, hyperedges_list, hyperedge_types, bond_feats_list

class MultiDataLoader(object):
    def __init__(self, dataloaders, n_batches):
        if n_batches <= 0:
            raise ValueError("n_batches should be > 0")
        self._dataloaders = dataloaders
        self._n_batches = np.maximum(1, n_batches)
        self._init_iterators()

    def _init_iterators(self):
        self._iterators = [iter(dl) for dl in self._dataloaders]

    def _get_nexts(self):
        def _get_next_dl_batch(di, dl):
            try:
                batch = next(dl)
            except StopIteration:
                new_dl = iter(self._dataloaders[di])
                self._iterators[di] = new_dl
                batch = next(new_dl)
            return batch

        return [_get_next_dl_batch(di, dl) for di, dl in enumerate(self._iterators)]

    def __iter__(self):
        for _ in range(self._n_batches):
            yield self._get_nexts()
        self._init_iterators()

    def __len__(self):
        return self._n_batches


class SourceOnlyDataLoader(MultiDataLoader):
    """Cycle source batches to the same epoch length as the DA training path."""
    def __init__(self, source_dataloader, n_batches):
        super().__init__([source_dataloader], n_batches)

    def __iter__(self):
        for batches in super().__iter__():
            yield batches[0]

def graph_collate_func(x):
    d_list, raw_smiles_list, preprocessed_smiles_list, fcfps, v_p, esm, y, hyperedges_list, hyperedge_types, bond_feats_list = zip(*x)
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
    _attach_hgcn_batch_metadata(d, node_counts, batch_hyperedges, batch_hyperedge_types)
    return (
        d,
        raw_smiles_list,
        preprocessed_smiles_list,
        torch.tensor(np.array(fcfps)),
        torch.tensor(np.array(v_p)),
        torch.tensor(np.array(esm)),
        torch.tensor(np.array(y)),
        batch_hyperedges,
        batch_hyperedge_types,
        torch.tensor(np.array(batch_bond_feats), dtype=torch.float32),
    )
