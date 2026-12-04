
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import dhg
import math

DHG_AVAILABLE = True


class MolecularHGCN(nn.Module):

    def __init__(self, in_feats=75, hidden_feats=[128,128,128],
                 max_nodes=130, aggr='mean', use_hyperedge_feat=True):
        super(MolecularHGCN, self).__init__()

        self.in_feats = in_feats
        self.hidden_feats = hidden_feats
        self.max_nodes = max_nodes
        self.aggr = aggr
        self.use_hyperedge_feat = use_hyperedge_feat
        self.output_feats = hidden_feats[-1]

        self.init_transform = nn.Linear(in_feats, hidden_feats[0], bias=False)

        self.hgcn_layers = nn.ModuleList()
        for i in range(len(hidden_feats)-1):
            self.hgcn_layers.append(
                HGNNConvLayer(
                    hidden_feats[i],
                    hidden_feats[i+1],
                    aggr,
                    use_hyperedge_feat
                )
            )

    def forward(self, batch_graph, hyperedges_list, hyperedge_types, device):

        node_feats = batch_graph.ndata['h']
        node_feats = self.init_transform(node_feats)

        metadata = getattr(batch_graph, '_hgcn_batch_metadata', None)
        node_counts = metadata[0] if metadata is not None else batch_graph.batch_num_nodes().tolist()
        total_nodes = node_feats.shape[0]

        if metadata is not None and metadata[1] is hyperedges_list and metadata[2] is hyperedge_types:
            batch_hyperedges, batch_types = metadata[3:5]
        else:
            # Preserve the original path for callers that do not use our collate functions.
            ranges = []
            start_idx = 0
            for n in node_counts:
                ranges.append((start_idx, start_idx + n))
                start_idx += n

            batch_hyperedges = []
            batch_types = []
            for he_idx, he in enumerate(hyperedges_list):
                for s, e in ranges:
                    if all(s <= v < e for v in he):
                        batch_hyperedges.append(he)
                        batch_types.append(hyperedge_types[he_idx])
                        break

        hg = dhg.Hypergraph(total_nodes, batch_hyperedges)
        hg = hg.to(device)
        type_tensor = torch.tensor(batch_types, dtype=torch.long, device=device)

        X = node_feats
        for layer in self.hgcn_layers:
            X = layer(X, hg, type_tensor)

        padded_output, node_mask = self._pad_batch_features(X, node_counts)
        return padded_output, node_mask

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


class HGNNConvLayer(nn.Module):

    def __init__(self, in_dim, out_dim, aggr='mean', use_hyperedge_feat=True):
        super(HGNNConvLayer, self).__init__()

        self.aggr = aggr
        self.use_hyperedge_feat = use_hyperedge_feat

        self.theta = nn.Linear(in_dim, out_dim)

        if use_hyperedge_feat:

            self.hyperedge_type_emb = nn.Embedding(3, out_dim)
            self.hyperedge_proj = nn.Linear(out_dim, out_dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.theta.weight, a=math.sqrt(5))
        if self.use_hyperedge_feat:
            nn.init.kaiming_uniform_(self.hyperedge_proj.weight, a=math.sqrt(5))
            nn.init.normal_(self.hyperedge_type_emb.weight, mean=0, std=0.02)

    def forward(self, X, hg, hyperedge_types=None):
        #residual = X
        X = self.theta(X)
        Y = hg.v2e(X, aggr=self.aggr)
        if self.use_hyperedge_feat and hyperedge_types is not None:
            Y = Y + self.hyperedge_type_emb(hyperedge_types)
            Y = self.hyperedge_proj(Y)
            Y = F.relu(Y)
        X = hg.e2v(Y, aggr=self.aggr)

        X = F.relu(X )
        return X
