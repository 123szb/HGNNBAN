import os
import random
import numpy as np
import torch
import dgl
import logging
from bisect import bisect_right

from torch._C import ScriptModuleSerializer

CHARPROTSET = {
    "A": 1,
    "C": 2,
    "B": 3,
    "E": 4,
    "D": 5,
    "G": 6,
    "F": 7,
    "I": 8,
    "H": 9,
    "K": 10,
    "M": 11,
    "L": 12,
    "O": 13,
    "N": 14,
    "Q": 15,
    "P": 16,
    "S": 17,
    "R": 18,
    "U": 19,
    "T": 20,
    "W": 21,
    "V": 22,
    "Y": 23,
    "X": 24,
    "Z": 25,
}

CHARPROTLEN = 25


def _attach_hgcn_batch_metadata(graph, node_counts, hyperedges, hyperedge_types):
    ends = []
    total = 0
    for count in node_counts:
        total += count
        ends.append(total)
    filtered_edges = []
    filtered_types = []
    for index, edge in enumerate(hyperedges):
        if edge:
            owner = bisect_right(ends, edge[0])
            if owner == len(ends):
                continue
            start = ends[owner - 1] if owner else 0
            if not all(start <= node < ends[owner] for node in edge):
                continue
        elif not node_counts:
            continue
        filtered_edges.append(edge)
        filtered_types.append(hyperedge_types[index])
    # DGL.to() shallow-copies these CPU metadata without moving them to CUDA.
    graph._hgcn_batch_metadata = (
        node_counts, hyperedges, hyperedge_types, filtered_edges, filtered_types,
    )


def set_seed(seed=1000):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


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
            new_edge = [v + offset for v in edge]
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
def mkdir(path):
    path = path.strip()
    path = path.rstrip("\\")
    is_exists = os.path.exists(path)
    if not is_exists:
        os.makedirs(path)


def integer_label_protein(sequence, max_length=1200):

    encoding = np.zeros(max_length)
    for idx, letter in enumerate(sequence[:max_length]):
        try:
            letter = letter.upper()
            encoding[idx] = CHARPROTSET[letter]
        except KeyError:
            logging.warning(
                f"character {letter} does not exists in sequence category encoding, skip and treat as " f"padding."
            )
    return encoding
