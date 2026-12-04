
import numpy as np
import torch
import torch.nn as nn
from dgllife.model.gnn import GCN


class MolecularGCN(nn.Module):
    def __init__(self, in_feats, dim_embedding=128, padding=True,
                 hidden_feats=None, activation=None, max_nodes=130, output_feats=None):
        super().__init__()
        self.init_transform = nn.Linear(in_feats, dim_embedding, bias=False)
        if padding:
            with torch.no_grad():
                self.init_transform.weight[-1].fill_(0)
        self.gnn = GCN(
            in_feats=dim_embedding,
            hidden_feats=hidden_feats,
            activation=activation,
            residual=[True] * len(hidden_feats),
            batchnorm=[True] * len(hidden_feats),
        )
        self.output_feats = hidden_feats[-1] if output_feats is None else output_feats
        self.output_transform = (
            nn.Linear(hidden_feats[-1], self.output_feats)
            if hidden_feats[-1] != self.output_feats else nn.Identity()
        )
        self.max_nodes = max_nodes

    def forward(self, batch_graph, hyperedges_list=None, hyperedge_types=None, device=None):
        # Do not pop 'h': training/validation and cached graphs may be reused.
        node_feats = self.init_transform(batch_graph.ndata['h'])
        node_feats = self.gnn(batch_graph, node_feats)
        node_feats = self.output_transform(node_feats)
        metadata = getattr(batch_graph, '_hgcn_batch_metadata', None)
        node_counts = metadata[0] if metadata is not None else batch_graph.batch_num_nodes().tolist()
        return self._pad_batch_features(node_feats, node_counts)

    def _pad_batch_features(self, X, node_counts):
        batch_size = len(node_counts)
        padded = torch.zeros(batch_size, self.max_nodes, self.output_feats, device=X.device)
        counts = np.asarray(node_counts, dtype=np.int64)
        positions = np.arange(self.max_nodes, dtype=np.int64)
        mask = positions[None, :] < counts[:, None]
        if mask.any():
            starts = np.cumsum(counts) - counts
            source = (starts[:, None] + positions[None, :])[mask]
            destination = np.flatnonzero(mask.reshape(-1))
            indices = torch.as_tensor(np.stack((source, destination)), dtype=torch.long, device=X.device)
            values = X.index_select(0, indices[0]).to(dtype=padded.dtype)
            padded.view(-1, self.output_feats).index_copy_(0, indices[1], values)
        node_mask = torch.as_tensor(mask, dtype=torch.bool, device=X.device)
        return padded, node_mask
