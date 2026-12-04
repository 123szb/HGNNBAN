
from __future__ import annotations

import argparse
import csv
import gc
import math
import re
import time
import traceback
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import dgl
import esm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from configs import get_cfg_defaults
from dataloader import DTIDataset
from hypergraph_constructor import preprocess_molecule
from models import HGNNBAN
from utils import CHARPROTSET, integer_label_protein, set_seed


DEFAULT_INPUT_CSV = r"C:\Users\29729\Desktop\案例研究\anliyanjiu.csv"
DEFAULT_TRAINED_MODEL = r"C:\Users\29729\Desktop\data\16\result\best_model_hyper_epoch_96.pth"
DEFAULT_ROW_INDEX = 0  # Zero-based data row index. Index 0 is the first row and 1 is the second, excluding the CSV header.
DEFAULT_NUM_ROWS = 1   # Use 1 for a single row or 10 for 10 consecutive rows from the starting index.
OUTPUT_ROOT = Path(r"/HGNNBan/HGNNBAN-main/inductive_mode/outputs/SHAP_result")
# Change a filename below or use Path(r"full file path") to choose a location for a specific result.
OUTPUT_FILES = {
    "hyperedge_weights": OUTPUT_ROOT / "hyperedge_shap_weights.csv",
    "protein_weights": OUTPUT_ROOT / "protein_shap_weights.csv",
    "hyperedge_plot": OUTPUT_ROOT / "hyperedge_shap_values.jpg",
    "protein_plot": OUTPUT_ROOT / "protein_shap_values.jpg",
    "molecular_plot": OUTPUT_ROOT / "molecular_hyperedges.jpg",
}
BATCH_ROW_DIR = "row_{row:03d}_{name}"  # Used for batch analysis. row is the one-based CSV data row number.
EDGE_NAMES = {0: "ring", 1: "functional_group", 2: "local_environment"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_csv", default=DEFAULT_INPUT_CSV)
    parser.add_argument("--row_index", type=int, default=DEFAULT_ROW_INDEX,
                        help="Zero-based starting data row: 0=first, 1=second, 2=third.")
    parser.add_argument("--num_rows", type=int, default=DEFAULT_NUM_ROWS,
                        help="Number of consecutive rows to analyze: 1=single row, 10=ten rows.")
    parser.add_argument("--trained_model", default=DEFAULT_TRAINED_MODEL)
    parser.add_argument("--config", default=str(Path(__file__).with_name("HGNNBAN_DA.yaml")))
    parser.add_argument("--output_dir",
                        help="Optional override for this run's result directory.")
    parser.add_argument("--protein_segment_size", type=int, default=16)
    parser.add_argument("--n_permutations", type=int, default=128,
                        help="Number of forward/reverse permutation pairs.")
    parser.add_argument("--exact_max_features", type=int, default=12,
                        help="Enumerate drug coalitions up to this hyperedge count; otherwise sample permutations.")
    parser.add_argument("--perturb_batch_size", type=int, default=64)
    parser.add_argument("--esm_batch_size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.row_index < 0 or not 0 <= args.exact_max_features <= 20:
        parser.error("row_index must be non-negative; exact_max_features must be between 0 and 20")
    for key in ("num_rows", "protein_segment_size", "n_permutations", "perturb_batch_size", "esm_batch_size"):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    return args


def load_pairs(path, row_index, num_rows):
    """Read the selected range once; validate its full extent before loading models."""
    if row_index < 0 or num_rows < 1:
        raise ValueError("row_index must be non-negative and num_rows must be positive")
    selected = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"SMILES", "Protein"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain SMILES and Protein columns")
        for index, row in enumerate(reader):
            if row_index <= index < row_index + num_rows:
                smiles = (row["SMILES"] or "").strip()
                sequence = "".join((row["Protein"] or "").split()).upper()
                if not smiles or not sequence:
                    raise ValueError(f"Data row {index + 1}: selected SMILES or Protein is empty")
                invalid = set(sequence).difference(CHARPROTSET)
                if invalid:
                    raise ValueError(f"Data row {index + 1}: unsupported protein symbols: {sorted(invalid)}")
                selected.append((index, smiles, sequence, row))
                if len(selected) == num_rows:
                    return selected
    raise IndexError(
        f"Requested data rows {row_index + 1}-{row_index + num_rows}, "
        f"but only {len(selected)} selected rows exist; reduce num_rows or row_index"
    )


def load_pair(path, row_index):
    # Public helper also used by compare_atom_shap.py; preserve its 3-item result.
    _, smiles, sequence, row = load_pairs(path, row_index, 1)[0]
    return smiles, sequence, row


def make_segments(length, size):
    return [(start, min(start + size, length)) for start in range(0, length, size)]


def masked_sequences(sequence, segments, masks):
    sequences = []
    for mask in masks:
        letters = list(sequence)
        for keep, (start, end) in zip(mask, segments):
            if not keep:
                letters[start:end] = ["X"] * (end - start)
        sequences.append("".join(letters))
    return sequences


def binding_probability(logits):
    if logits.ndim == 1 or logits.shape[-1] == 1:
        return torch.sigmoid(logits.reshape(-1))
    return torch.softmax(logits, dim=-1)[:, 1]


def load_checkpoint(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    if not isinstance(state, dict):
        raise TypeError("Checkpoint must contain a state dictionary")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


class ESMEncoder:
    def __init__(self, device):
        print("Loading ESM1b once (layer 33, residue mean pooling)...", flush=True)
        self.model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
        self.model = self.model.eval().to(device).requires_grad_(False)
        self.converter = alphabet.get_batch_converter()
        self.device = device

    @torch.no_grad()
    def encode(self, sequences):
        sequences = [sequence[:1022] for sequence in sequences]
        _, _, tokens = self.converter([(str(index), sequence) for index, sequence in enumerate(sequences)])
        result = self.model(tokens.to(self.device), repr_layers=[33], return_contacts=False)
        representations = result["representations"][33]
        return torch.stack([representations[index, 1:len(sequence) + 1].mean(0)
                            for index, sequence in enumerate(sequences)])


@torch.no_grad()
def masked_drug_features(model, graph, edges, edge_types, masks, device):
    extractor = model.drug_extractor
    count = len(masks)
    features = graph.ndata["h"].new_zeros((count, extractor.max_nodes, extractor.output_feats))
    node_mask = torch.arange(extractor.max_nodes, device=device)[None, :] < graph.num_nodes()
    node_mask = node_mask.expand(count, -1)
    active_rows = np.flatnonzero(np.any(masks, axis=1))
    if len(active_rows):
        batch_graph = dgl.batch([graph] * len(active_rows))
        batch_edges, batch_types = [], []
        for batch_index, row in enumerate(active_rows):
            offset = batch_index * graph.num_nodes()
            for edge_index in np.flatnonzero(masks[row]):
                batch_edges.append([atom + offset for atom in edges[edge_index]])
                batch_types.append(edge_types[edge_index])
        active_features, _ = extractor(batch_graph, batch_edges, batch_types, device)
        features[torch.as_tensor(active_rows, device=device)] = active_features
    # Empty coalitions have zero node-to-edge-to-node messages, not fabricated edges.
    return features, node_mask


class CasePredictor:
    def __init__(self, model, graph, smiles, sequence, edges, edge_types, segments, encoder, device):
        self.model, self.graph, self.device = model, graph, device
        self.sequence = sequence[:1200]
        self.edges, self.edge_types, self.segments = edges, edge_types, segments
        self.encoder = encoder
        tokens = torch.as_tensor(integer_label_protein(self.sequence), dtype=torch.long, device=device)[None, :]
        with torch.no_grad():
            embedding = encoder.encode([self.sequence])
            self.chemberta = model.molecule_FCFP([smiles])
            local_drug, self.drug_mask = model.drug_extractor(graph, edges, edge_types, device)
            self.drug = model.mol_fusion(local_drug, self.chemberta)
            self.drug = self.drug.masked_fill(~self.drug_mask.unsqueeze(-1), 0)
            self.protein, self.protein_mask = self.encode_protein(tokens, embedding)
            self.original_probability = float(self.score(self.drug, self.protein,
                                                        self.drug_mask, self.protein_mask)[0])
            _, _, logits, _ = model(graph, [smiles], tokens, embedding, edges, edge_types, device, mode="eval")
            direct = float(binding_probability(logits)[0])
        if not math.isclose(direct, self.original_probability, rel_tol=1e-5, abs_tol=1e-6):
            raise RuntimeError(f"SHAP split path differs from model.forward: {self.original_probability} vs {direct}")

    def encode_protein(self, tokens, embedding):
        local = self.model.protein_extractor(tokens)
        valid = self.model.protein_extractor.output_mask(tokens, local.size(1))
        features = self.model.pro_fusion(local, self.model.protein_esm(embedding))
        return features.masked_fill(~valid.unsqueeze(-1), 0), valid

    def score(self, drug, protein, drug_mask, protein_mask):
        joint, _ = self.model.bcn(drug, protein, v_mask=drug_mask, q_mask=protein_mask)
        return binding_probability(self.model.mlp_classifier(joint))

    @torch.no_grad()
    def drug_predictions(self, masks):
        local, valid = masked_drug_features(self.model, self.graph, self.edges, self.edge_types, masks, self.device)
        count = len(masks)
        drug = self.model.mol_fusion(local, self.chemberta.expand(count, -1, -1))
        drug = drug.masked_fill(~valid.unsqueeze(-1), 0)
        return self.score(drug, self.protein.expand(count, -1, -1), valid,
                          self.protein_mask.expand(count, -1)).cpu().numpy()

    @torch.no_grad()
    def protein_predictions(self, masks):
        sequences = masked_sequences(self.sequence, self.segments, masks)
        embeddings = self.encoder.encode(sequences)
        tokens = torch.as_tensor(np.stack([integer_label_protein(sequence) for sequence in sequences]),
                                 dtype=torch.long, device=self.device)
        protein, valid = self.encode_protein(tokens, embeddings)
        count = len(masks)
        return self.score(self.drug.expand(count, -1, -1), protein,
                          self.drug_mask.expand(count, -1), valid).cpu().numpy()


class CoalitionGame:
    def __init__(self, predict, n_features, batch_size, name):
        self.predict, self.n_features, self.batch_size, self.name = predict, n_features, batch_size, name
        self.cache = {}
        self.full = (1 << n_features) - 1

    def values(self, identifiers):
        identifiers = list(identifiers)
        missing = list(dict.fromkeys(identifier for identifier in identifiers if identifier not in self.cache))
        last_print = time.monotonic()
        for offset in range(0, len(missing), self.batch_size):
            chunk = missing[offset:offset + self.batch_size]
            masks = np.array([[(identifier >> feature) & 1 for feature in range(self.n_features)]
                              for identifier in chunk], dtype=np.uint8)
            values = np.asarray(self.predict(masks), dtype=np.float64).reshape(-1)
            if len(values) != len(chunk) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError(f"{self.name}: predictor returned invalid binding probabilities")
            self.cache.update(zip(chunk, values.tolist()))
            if time.monotonic() - last_print >= 10 or offset + len(chunk) == len(missing):
                print(f"{self.name}: predicted {offset + len(chunk)}/{len(missing)} new coalitions", flush=True)
                last_print = time.monotonic()
        return np.array([self.cache[identifier] for identifier in identifiers])


@dataclass
class ShapResult:
    values: np.ndarray
    standard_error: np.ndarray
    baseline: float
    prediction: float


def exact_shap(game):
    n = game.n_features
    predictions = game.values(range(1 << n))
    values = np.zeros(n)
    for feature in range(n):
        bit = 1 << feature
        for coalition in range(1 << n):
            if not coalition & bit:
                weight = 1 / (n * math.comb(n - 1, coalition.bit_count()))
                values[feature] += weight * (predictions[coalition | bit] - predictions[coalition])
    return ShapResult(values, np.zeros(n), float(predictions[0]), float(predictions[-1]))


def permutation_shap(game, n_permutations, seed):
    n = game.n_features
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(n) for _ in range(n_permutations)]
    paths = []
    for order in orders:
        pair = []
        for traversal in (order, order[::-1]):
            path, coalition = [0], 0
            for feature in traversal:
                coalition |= 1 << int(feature)
                path.append(coalition)
            pair.append(path)
        paths.append(pair)
    game.values(identifier for pair in paths for path in pair for identifier in path)
    marginals = np.zeros((n_permutations, n))
    for index, (order, pair) in enumerate(zip(orders, paths)):
        for traversal, path in zip((order, order[::-1]), pair):
            marginals[index, traversal] += np.diff(game.values(path)) / 2
    values = marginals.mean(axis=0)
    standard_error = (marginals.std(axis=0, ddof=1) / np.sqrt(n_permutations)
                      if n_permutations > 1 else np.full(n, np.nan))
    baseline, prediction = game.values([0, game.full])
    return ShapResult(values, standard_error, float(baseline), float(prediction))


def save_jpg(figure, path):
    with path.open("xb") as stream:
        figure.savefig(stream, format="jpg", dpi=220, bbox_inches="tight", facecolor="white",
                       pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(figure)


def draw_attributions(labels, result, title, destination):
    values = result.values
    errors = np.nan_to_num(result.standard_error)
    colors = ["#BD3549" if value >= 0 else "#2D6EAD" for value in values]
    figure, axis = plt.subplots(figsize=(11, max(4.2, len(values) * 0.30 + 1.5)))
    axis.barh(range(len(values)), values, color=colors, xerr=errors, capsize=2)
    axis.set_yticks(range(len(labels)), labels)
    axis.invert_yaxis()
    axis.axvline(0, color="#666666", linewidth=0.8)
    axis.set_xlabel("SHAP value (binding-probability units); error bars: sampling SE")
    axis.set_title(f"{title}\nBaseline {result.baseline:.6f}   Prediction {result.prediction:.6f}")
    axis.spines[["right", "top"]].set_visible(False)
    save_jpg(figure, destination)


def draw_hyperedges(mol, edges, types, values, path):
    columns = min(3, len(edges))
    rows = math.ceil(len(edges) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 4.4, rows * 3.6), squeeze=False)
    scale = max(float(np.max(np.abs(values))), 1e-12)
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= len(edges):
            continue
        atoms = sorted(edges[index])
        bonds = [bond.GetIdx() for bond in mol.GetBonds()
                 if bond.GetBeginAtomIdx() in atoms and bond.GetEndAtomIdx() in atoms]
        strength = abs(float(values[index])) / scale
        target = np.array([0.75, 0.18, 0.25] if values[index] >= 0 else [0.15, 0.40, 0.72])
        color = tuple(1 - (1 - target) * (0.25 + 0.65 * strength))
        drawer = rdMolDraw2D.MolDraw2DCairo(650, 460)
        drawer.drawOptions().addAtomIndices = True
        drawer.DrawMolecule(mol, highlightAtoms=atoms, highlightBonds=bonds,
                            highlightAtomColors={atom: color for atom in atoms},
                            highlightBondColors={bond: color for bond in bonds})
        drawer.FinishDrawing()
        with Image.open(BytesIO(drawer.GetDrawingText())) as picture:
            axis.imshow(picture.convert("RGB"))
        axis.set_title(f"E{index + 1:02d}  {EDGE_NAMES[types[index]]}\nSHAP {values[index]:+.6f}", fontsize=10)
    figure.suptitle("Conditional hyperedge SHAP; atom labels are 0-based indices", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    save_jpg(figure, path)


def analyze_pair(args, pair, config, model, encoder, device, output_paths):
    """Run the original two SHAP games for one row with an independent cache."""
    smiles, sequence, source_row = pair
    print(f"Protein length={len(sequence)}; CNN covers <=1200, ESM covers <=1022 residues", flush=True)
    set_seed(args.seed)
    data = DTIDataset([0], pd.DataFrame({"SMILES": [smiles], "Protein": [sequence]}), config,
                      max_drug_nodes=config.DRUG.MAX_NODES)
    graph, canonical_smiles, edges, edge_types, _ = data._build_molecule(smiles, 0)
    mol = preprocess_molecule(smiles)
    if not edges:
        raise ValueError("Selected molecule has no valid hyperedges to explain")
    graph = graph.to(device)
    print(f"Atoms={graph.num_nodes()}; hyperedges={len(edges)}; device={device}", flush=True)
    segments = make_segments(min(len(sequence), 1200), args.protein_segment_size)
    predictor = CasePredictor(model, graph, canonical_smiles, sequence, edges, edge_types, segments, encoder, device)
    original = predictor.original_probability
    print(f"Original probability={original:.8f}; protein segments={len(segments)}", flush=True)
    csv_probability = source_row.get("pred", "")
    csv_probability = float(csv_probability) if csv_probability else None
    if csv_probability is not None and not math.isclose(original, csv_probability, rel_tol=1e-5, abs_tol=1e-6):
        print(f"Note: CSV pred={csv_probability:.8f} differs from this checkpoint's recomputed score; SHAP uses {original:.8f}.", flush=True)
    drug_game = CoalitionGame(predictor.drug_predictions, len(edges), args.perturb_batch_size, "Drug")
    protein_game = CoalitionGame(predictor.protein_predictions, len(segments), args.esm_batch_size, "Protein (CNN+ESM)")
    for game in (drug_game, protein_game):
        full_prediction = game.values([game.full])[0]
        if not math.isclose(full_prediction, original, rel_tol=1e-5, abs_tol=1e-6):
            raise RuntimeError(f"{game.name}: all-kept coalition does not match original prediction")
    drug_result = (exact_shap(drug_game) if len(edges) <= args.exact_max_features
                   else permutation_shap(drug_game, args.n_permutations, args.seed))
    edge_rows = []
    for index, (edge, edge_type) in enumerate(zip(edges, edge_types)):
        edge_rows.append({"feature": f"E{index + 1:02d}", "hyperedge_index_0based": index,
                          "hyperedge_type": EDGE_NAMES[edge_type], "atom_indices_0based": " ".join(map(str, sorted(edge))),
                          "atom_symbols": " ".join(mol.GetAtomWithIdx(atom).GetSymbol() for atom in sorted(edge)),
                          "fragment_smiles": Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(edge), canonical=True),
                          "shap_value": drug_result.values[index], "sampling_standard_error": drug_result.standard_error[index]})
    for path in output_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(edge_rows).to_csv(output_paths["hyperedge_weights"], mode="x", index=False, encoding="utf-8-sig")
    draw_attributions([f"E{index + 1:02d}  {EDGE_NAMES[edge_type]}" for index, edge_type in enumerate(edge_types)],
                      drug_result, "Conditional molecular hyperedge SHAP (ChemBERTa fixed)",
                      output_paths["hyperedge_plot"])
    draw_hyperedges(mol, edges, edge_types, drug_result.values, output_paths["molecular_plot"])
    print(f"Drug SHAP saved. Computing full-sequence protein SHAP with {args.n_permutations} permutation pairs...", flush=True)
    protein_result = permutation_shap(protein_game, args.n_permutations, args.seed + 1)
    protein_rows = [{"feature": f"S{index + 1:02d}", "segment_index_0based": index,
                     "residue_start_1based": start + 1, "residue_end_1based": end, "sequence": sequence[start:end],
                     "cnn_residues_in_segment": end - start,
                     "esm_residues_in_segment": max(0, min(end, 1022) - start),
                     "shap_value": protein_result.values[index], "sampling_standard_error": protein_result.standard_error[index]}
                    for index, (start, end) in enumerate(segments)]
    pd.DataFrame(protein_rows).to_csv(output_paths["protein_weights"], mode="x", index=False, encoding="utf-8-sig")
    draw_attributions([f"S{index + 1:02d}  {start + 1}-{end}" for index, (start, end) in enumerate(segments)],
                      protein_result, "Protein sequence SHAP (CNN and ESM both recomputed)",
                      output_paths["protein_plot"])
    for result in (drug_result, protein_result):
        if abs(result.baseline + result.values.sum() - result.prediction) > 1e-6:
            raise RuntimeError("SHAP contributions fail the additivity check")
    print(f"Finished. Drug baseline={drug_result.baseline:.8f}; protein baseline={protein_result.baseline:.8f}", flush=True)
    print("Result files:\n" + "\n".join(str(path) for path in output_paths.values()), flush=True)


def plan_outputs(args, selected):
    """Resolve the configured file paths and check for collisions before inference."""
    override_dir = Path(args.output_dir).resolve() if args.output_dir else None
    outputs = []
    names = []
    seen_paths = set()
    for row_index, _, _, source_row in selected:
        name = source_row.get("ingredient_name") or f"row_{row_index + 1}"
        names.append(name)
        row_dir = ""
        if len(selected) > 1:
            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:60] or "molecule"
            row_dir = BATCH_ROW_DIR.format(row=row_index + 1, name=safe_name)
        row_paths = {}
        for kind, configured_path in OUTPUT_FILES.items():
            configured_path = Path(configured_path)
            directory = override_dir or configured_path.parent
            path = (directory / row_dir / configured_path.name).resolve()
            if path in seen_paths:
                raise ValueError(f"Multiple results use the same file path: {path}")
            if path.exists():
                raise FileExistsError(f"Result file already exists: {path}")
            seen_paths.add(path)
            row_paths[kind] = path
        outputs.append(row_paths)
    return outputs, names


def main(argv=None):
    args = parse_args(argv)
    selected = load_pairs(args.input_csv, args.row_index, args.num_rows)
    outputs, names = plan_outputs(args, selected)
    config = get_cfg_defaults()
    config.merge_from_file(args.config)
    if not (config.DRUG.USE_HYPERGRAPH and config.FUSION.USE and config.BCN.USE):
        raise ValueError("This SHAP analysis requires the Full HGCN + FF + BAN configuration")
    config.freeze()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Selected {len(selected)} data row(s): {args.row_index + 1}-{args.row_index + args.num_rows}; "
          f"device={device}", flush=True)
    print("Loading HGNNBAN and strictly matching the supplied checkpoint once...", flush=True)
    model = HGNNBAN(**config)
    load_checkpoint(model, args.trained_model)
    model = model.eval().to(device).requires_grad_(False)
    if not len(model.drug_extractor.hgcn_layers):
        raise ValueError("A model without hypergraph convolution cannot have hyperedge attributions")
    encoder = ESMEncoder(device)
    failures = 0
    for position, (selected_row, output_paths, name) in enumerate(zip(selected, outputs, names), 1):
        row_index, smiles, sequence, source_row = selected_row
        print(f"\n[{position}/{len(selected)}] Analyzing data row {row_index + 1}: {name}", flush=True)
        try:
            analyze_pair(args, (smiles, sequence, source_row), config, model, encoder, device, output_paths)
        except Exception as error:
            print(f"Data row {row_index + 1} failed: {type(error).__name__}: {error}", flush=True)
            if args.num_rows == 1:
                raise
            failures += 1
            traceback.print_exc()
        finally:
            # Per-row graphs, predictors and coalition caches have left analyze_pair's scope.
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"\nSHAP finished: {len(selected) - failures} succeeded, {failures} failed.", flush=True)
    if failures:
        raise RuntimeError(f"{failures} row(s) failed. See the errors above.")


if __name__ == "__main__":
    main()
