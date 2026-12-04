import torch.nn as nn
import torch.nn.functional as F
import torch
import numpy as np
import math
from dgllife.model.gnn import GCN
from ban import BANLayer
from torch.nn.utils.weight_norm import weight_norm
from transformers import AutoTokenizer, RobertaModel
from sklearn.preprocessing import StandardScaler

from models_hgcn import MolecularHGCN
from models_gcn import MolecularGCN


def binary_cross_entropy(pred_output, labels, label_smoothing=0.0):
    loss_fct = torch.nn.BCELoss()
    m = nn.Sigmoid()
    n = torch.squeeze(m(pred_output), 1)
    if label_smoothing > 0.0:
        labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
    loss = loss_fct(n, labels)
    return n, loss


'''
def binary_cross_entropy(pred_output, labels, weights):
    loss_fct = torch.nn.BCELoss(weight=weights)
    m = nn.Sigmoid()
    n = torch.squeeze(m(pred_output), 1)
    loss = loss_fct(n, labels.float())
    return n, loss
'''


def cross_entropy_logits(linear_output, label, weights=None, label_smoothing=0.0, focal_gamma=0.0):
    n = F.softmax(linear_output, dim=1)[:, 1]
    label_long = label.long()
    if focal_gamma > 0:
        log_probs = F.log_softmax(linear_output, dim=1)
        pt = log_probs.exp().gather(1, label_long.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - pt) ** focal_gamma
        ce_loss = F.nll_loss(log_probs, label_long, weight=weights, reduction='none')
        loss = (focal_weight * ce_loss).mean()
    else:
        loss = F.cross_entropy(linear_output, label_long, weight=weights,
                               label_smoothing=label_smoothing)
    return n, loss


def entropy_logits(linear_output):
    p = F.softmax(linear_output, dim=1)
    loss_ent = -torch.sum(p * (torch.log(p + 1e-5)), dim=1)
    return loss_ent


def pairwise_ranking_loss(scores, labels, v_p_prot, margin=1.0):

    batch_size = scores.shape[0]
    if batch_size < 2:
        return torch.tensor(0.0, device=scores.device, requires_grad=True)

    if scores.dim() > 1 and scores.shape[1] > 1:
        scores = F.softmax(scores, dim=1)[:, 1]
    else:
        scores = scores.view(-1)
    labels = labels.view(-1).long()

    # same_prot[i,j] is True when i and j share the same protein.
    same_prot = torch.all(v_p_prot.unsqueeze(0) == v_p_prot.unsqueeze(1), dim=2)

    # pos_i_neg_j[i,j] is True when i is a positive example and j is a negative example.
    pos_i_neg_j = (labels.unsqueeze(1) == 1) & (labels.unsqueeze(0) == 0)

    valid = same_prot & pos_i_neg_j
    n_pairs = valid.sum()
    if n_pairs == 0:
        return torch.tensor(0.0, device=scores.device, requires_grad=True)

    diff = scores.unsqueeze(1) - scores.unsqueeze(0)  # score_i - score_j
    loss_per_pair = F.relu(margin - diff) * valid.float()
    return loss_per_pair.sum() / n_pairs


class HGNNBAN(nn.Module):
    def __init__(self, **config):
        super().__init__()
        drug_in_feats = config["DRUG"]["NODE_IN_FEATS"]
        drug_embedding = config["DRUG"]["NODE_IN_EMBEDDING"]
        drug_hidden_feats = config["DRUG"]["HIDDEN_LAYERS"]
        protein_emb_dim = config["PROTEIN"]["EMBEDDING_DIM"]
        num_filters = config["PROTEIN"]["NUM_FILTERS"]
        kernel_size = config["PROTEIN"]["KERNEL_SIZE"]
        mlp_in_dim = config["DECODER"]["IN_DIM"]
        mlp_hidden_dim = config["DECODER"]["HIDDEN_DIM"]
        mlp_out_dim = config["DECODER"]["OUT_DIM"]
        drug_padding = config["DRUG"]["PADDING"]
        protein_padding = config["PROTEIN"]["PADDING"]
        out_binary = config["DECODER"]["BINARY"]
        ban_heads = config["BCN"]["HEADS"]
        self.use_ff = config.get("FUSION", {}).get("USE", True)
        self.use_ban = config["BCN"].get("USE", True)
        self.use_hypergraph = config["DRUG"].get("USE_HYPERGRAPH", True)
        if self.use_hypergraph:
            self.drug_extractor = MolecularHGCN(
                in_feats=drug_in_feats,
                hidden_feats=drug_hidden_feats,
                max_nodes=config["DRUG"]["MAX_NODES"],
                aggr=config["DRUG"]["AGGR_TYPE"],
                use_hyperedge_feat=config["DRUG"]["USE_HYPEREDGE_FEAT"]
            )
        else:
            self.drug_extractor = MolecularGCN(
                in_feats=drug_in_feats,
                dim_embedding=drug_embedding,
                padding=drug_padding,
                hidden_feats=[128],
                max_nodes=config["DRUG"]["MAX_NODES"],
                output_feats=drug_hidden_feats[-1],
            )
        self.molecule_FCFP = ChemBERTaTransform() if self.use_ff else None
        self.protein_esm = LinearTransform_esm() if self.use_ff else None
        self.mol_fusion = molFusion() if self.use_ff else None
        self.pro_fusion = proFusion() if self.use_ff else None
        self.protein_extractor = ProteinCNN(protein_emb_dim, num_filters, kernel_size, protein_padding)

        if self.use_ban:
            self.bcn = weight_norm(
                BANLayer(v_dim=drug_hidden_feats[-1], q_dim=num_filters[-1], h_dim=mlp_in_dim, h_out=ban_heads),
                name='h_mat', dim=None)
        else:
            if drug_hidden_feats[-1] + num_filters[-1] != mlp_in_dim:
                raise ValueError('Without BAN, DECODER.IN_DIM must equal drug + protein feature dimensions')
            self.bcn = None
        self.mlp_classifier = MLPDecoder(mlp_in_dim, mlp_hidden_dim, mlp_out_dim, binary=out_binary)
        self.scaler = StandardScaler()

    def forward(self, bg_d, bg_smiles, v_p, v_p_esm, hyperedges_list, hyperedge_types, device, mode="train"):
        v_d, drug_mask = self.drug_extractor(
            bg_d, hyperedges_list, hyperedge_types, device
        )

        if self.use_ff:
            v_smiles_fcfp = self.molecule_FCFP(bg_smiles)
            v_fusion = self.mol_fusion(v_d, v_smiles_fcfp)
        else:
            v_fusion = v_d
        v_fusion = v_fusion.masked_fill(~drug_mask.unsqueeze(-1), 0.0)

        protein_tokens = v_p
        v_p = self.protein_extractor(protein_tokens)
        protein_mask = self.protein_extractor.output_mask(
            protein_tokens, v_p.size(1)
        )
        if self.use_ff:
            v_p_esm = self.protein_esm(v_p_esm)
            v_p_fusion = self.pro_fusion(v_p, v_p_esm)
        else:
            v_p_fusion = v_p
        v_p_fusion = v_p_fusion.masked_fill(~protein_mask.unsqueeze(-1), 0.0)
        if self.use_ban:
            f, att = self.bcn(
                v_fusion,
                v_p_fusion,
                v_mask=drug_mask,
                q_mask=protein_mask,
            )
        else:
            drug_pooled = v_fusion.sum(dim=1) / drug_mask.sum(dim=1, keepdim=True).clamp_min(1)
            protein_pooled = v_p_fusion.sum(dim=1) / protein_mask.sum(dim=1, keepdim=True).clamp_min(1)
            f = torch.cat((drug_pooled, protein_pooled), dim=1)

        # f_numpy = f.detach().cpu().numpy()
        # _scaled = torch.tensor(self.scaler.fit_transform(f_numpy))
        # f_scaled = f_scaled.to(device)
        # f = torch.cat((v_fusion ,v_p), dim=0)

        score = self.mlp_classifier(f)
        if mode == "train":
            return v_fusion, v_p_fusion, f, score
        elif mode == "eval":
            return v_fusion, v_p_fusion, score, f


class ChemBERTaTransform(nn.Module):

    def __init__(self, model_name="DeepChem/ChemBERTa-77M-MTR"):
        super().__init__()
        self.chemberta = RobertaModel.from_pretrained(model_name, num_labels=2, add_pooling_layer=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.linear1 = nn.Linear(384, 512)
        self.linear2 = nn.Linear(512, 128)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, smiles_or_cls):

        device = self.linear1.weight.device
        if torch.is_tensor(smiles_or_cls):
            x = smiles_or_cls.to(device=device, dtype=self.linear1.weight.dtype)
            if x.ndim == 3 and x.shape[1] == 1:
                x = x[:, 0, :]
            if x.ndim != 2 or x.shape[1] != 384:
                raise ValueError(
                    "Cached ChemBERTa CLS features must have shape [B, 384] "
                    "or [B, 1, 384]"
                )
        else:
            enc = self.tokenizer(list(smiles_or_cls), return_tensors='pt',
                                 padding='max_length', max_length=130, truncation=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = self.chemberta(**enc)
            x = out.last_hidden_state[:, 0, :]  # CLS token: (B, 384)
        x = torch.relu(self.linear1(x))
        x = self.dropout(x)
        x = x.unsqueeze(1)  # (B, 1, 512)
        x = torch.relu(self.linear2(x))
        return x  # (B, 1, 128)


class LinearTransform_esm(nn.Module):
    def __init__(self):
        super(LinearTransform_esm, self).__init__()
        self.linear1 = nn.Linear(1280, 512)
        self.linear2 = nn.Linear(512, 128)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        # Reshape the input tensor to [batch_size, 1024]
        x = x.view(x.size(0), -1)

        # Apply the first linear layer
        x = torch.relu(self.linear1(x))
        x = self.dropout(x)
        x = x.unsqueeze(1)  # Add a singleton dimension to match [batch_size, 1, 512]

        # Apply the second linear layer
        x = torch.relu(self.linear2(x))

        return x


class molFusion(nn.Module):
    def __init__(self):
        super(molFusion, self).__init__()

    def forward(self, A, B):
        b_norm = B.norm(p=2, dim=-1, keepdim=True)
        B = B / b_norm.clamp_min(1e-6)
        result_1 = torch.matmul(A, B.transpose(1, 2))
        #result_1 = F.softmax(result_1 / (A.size(-1) ** 0.5), dim=-1)  # scaled dot-product,130×1
        result_2 = torch.matmul(result_1, B)#
        final_result = torch.add(result_2, A)
        return final_result


class proFusion(nn.Module):
    def __init__(self):
        super(proFusion, self).__init__()

    def forward(self, A, B):
        b_norm = B.norm(p=2, dim=-1, keepdim=True)
        B = B / b_norm.clamp_min(1e-6)
        result_1 = torch.matmul(A, B.transpose(1, 2))
        # result_1 = F.softmax(result_1 / (A.size(-1) ** 0.5), dim=-1)
        result_2 = torch.matmul(result_1, B)
        final_result = torch.add(result_2, A)
        return final_result


class ProteinCNN(nn.Module):
    def __init__(self, embedding_dim, num_filters, kernel_size, padding=True):
        super(ProteinCNN, self).__init__()
        if padding:
            self.embedding = nn.Embedding(26, embedding_dim, padding_idx=0)
        else:
            self.embedding = nn.Embedding(26, embedding_dim)
        in_ch = [embedding_dim] + num_filters
        self.in_ch = in_ch[-1]
        kernels = kernel_size
        self.output_length_reduction = sum(kernel - 1 for kernel in kernels)
        self.conv1 = nn.Conv1d(in_channels=in_ch[0], out_channels=in_ch[1], kernel_size=kernels[0])
        self.bn1 = nn.BatchNorm1d(in_ch[1])
        self.conv2 = nn.Conv1d(in_channels=in_ch[1], out_channels=in_ch[2], kernel_size=kernels[1])
        self.bn2 = nn.BatchNorm1d(in_ch[2])
        self.conv3 = nn.Conv1d(in_channels=in_ch[2], out_channels=in_ch[3], kernel_size=kernels[2])
        self.bn3 = nn.BatchNorm1d(in_ch[3])

    def forward(self, v):
        v = self.embedding(v.long())
        v = v.transpose(2, 1)
        v = self.bn1(F.relu(self.conv1(v)))
        v = self.bn2(F.relu(self.conv2(v)))
        v = self.bn3(F.relu(self.conv3(v)))

        v = v.transpose(1, 2).contiguous()
        return v

    def output_mask(self, tokens, output_length):

        sequence_lengths = tokens.ne(0).sum(dim=1)
        valid_lengths = (sequence_lengths - self.output_length_reduction).clamp(
            min=0, max=output_length
        )
        positions = torch.arange(output_length, device=tokens.device).unsqueeze(0)
        return positions < valid_lengths.unsqueeze(1)


class MLPDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, binary=1):
        super(MLPDecoder, self).__init__()
        self.dropout = nn.Dropout(p=0.3)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)
        self.bn3 = nn.BatchNorm1d(out_dim)
        self.fc4 = nn.Linear(out_dim, binary)

    def forward(self, x):
        x = self.dropout(self.bn1(F.relu(self.fc1(x))))
        x = self.dropout(self.bn2(F.relu(self.fc2(x))))
        x = self.dropout(self.bn3(F.relu(self.fc3(x))))
        x = self.fc4(x)
        return x


class SimpleClassifier(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, dropout):
        super(SimpleClassifier, self).__init__()
        layers = [
            weight_norm(nn.Linear(in_dim, hid_dim), dim=None),
            nn.ReLU(),
            nn.Dropout(dropout, inplace=True),
            weight_norm(nn.Linear(hid_dim, out_dim), dim=None)
        ]
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        logits = self.main(x)
        return logits


class RandomLayer(nn.Module):
    def __init__(self, input_dim_list, output_dim=256):
        super(RandomLayer, self).__init__()
        self.input_num = len(input_dim_list)
        self.output_dim = output_dim

        for i in range(self.input_num):
            self.register_buffer(f'random_matrix_{i}', 
                                torch.randn(input_dim_list[i], output_dim))

    def forward(self, input_list):
        return_list = [torch.mm(input_list[i], getattr(self, f'random_matrix_{i}')) 
                       for i in range(self.input_num)]
        return_tensor = return_list[0] / math.pow(float(self.output_dim), 1.0 / len(return_list))
        for single in return_list[1:]:
            return_tensor = torch.mul(return_tensor, single)
        return return_tensor
